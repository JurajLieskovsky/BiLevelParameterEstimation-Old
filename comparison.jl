using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff
using Printf
using Parameters
using DataFrames, CSV

include("MHE.jl")
using .MHE

include("JMHE.jl")
using .JMHE

include("UpperLevel.jl")
using .UpperLevel

include("VibrationSetup.jl")
using .VibrationSetup

# Dimensions
nx = 4
nu = 2
nz = 2
nθ = 6

nw = 2
nv = nz

nq = Int(nx / 2)

# Dynamics
h = 1e-3
θ = [1.157, 0.520, 1001, 406, 5.2, 1.8]
# θ = [1.0, 0.500, 1000, 400, 1.0, 1.0]

for i in 1:nθ
    @printf("θ[%d]: %f\n", i, θ[i])
end

params = VibrationSetup.System(θ...)

@assert isapprox(
    ForwardDiff.jacobian(x_ -> VibrationSetup.f(params, rand(nx), x_, rand(nu), h), rand(nx)),
    VibrationSetup.A(params, h)
)
@assert isapprox(
    -ForwardDiff.jacobian(x_ -> VibrationSetup.f(params, x_, rand(nx), rand(nu), h), rand(nx)),
    VibrationSetup.E(params, h)
)
@assert isapprox(
    ForwardDiff.jacobian(u_ -> VibrationSetup.f(params, rand(nx), rand(nx), u_, h), rand(nu)),
    VibrationSetup.B(h)
)

E(θ) = VibrationSetup.E(VibrationSetup.System(θ...), h)
A(θ) = VibrationSetup.A(VibrationSetup.System(θ...), h)
B = VibrationSetup.B(h)
dfdθ(x0, x1) = ForwardDiff.jacobian(θ_ -> VibrationSetup.f(VibrationSetup.System(θ_...), x1, x0, rand(nu), h), zeros(nθ))

dλfdxθ(λ0, x0, x1) = ForwardDiff.jacobian(
    θ_ -> ForwardDiff.gradient(
        x -> λ0' * VibrationSetup.f(VibrationSetup.System(θ_...), x1, x, rand(nu), h),
        x0
    ),
    zeros(nθ)
)

@assert all(abs.(eigen(E(θ) \ A(θ)).values) .<= 1)

C = hcat(Matrix{Float64}(I, nz, nq), zeros(nz, nq))
G = copy(B)

# Noise model
Q = 3e2 * Matrix{Float64}(I, nw, nw)
R = 1e8 * Matrix{Float64}(I, nv, nv)

## initial conditions
P0 = diagm([0, 0, 1e-12, 1e-12])
x0 = zeros(nx)

## Rollout
df = CSV.read("experimental_data.csv", DataFrame, header=["t", "u0", "z0", "za"])

# N = nrow(df)-1
skip = 10
N = 13000

long_range = 1:skip:skip*(N+1)
short_range = 1:skip:skip*N

us = map(u0 -> vcat(u0, 0), df[short_range, :u0])
cs = map(u -> B * u, us)
zs = map(z -> 1e-3 * Vector(z), eachrow(df[long_range, [:z0, :za]]))

## Non-parametric Smoother (reference)
reference_system = MHE.System{Float64}(E(θ), A(θ), G, C, Q, R)
reference_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(reference_workset, P0, x0)

MHE.smoothen(reference_workset, reference_system, zs, cs)

# Objective evaluation utility
function evaluate(P0, Q, R, x, w, v)
    0.5 * (x[1] - x0)' * P0 * (x[1] - x0) + 0.5 * mapreduce(wk -> wk' * Q * wk, +, w) + 0.5 * mapreduce(vk -> vk' * R * vk, +, v)
end

# Reference plot
#= ref_plt = plot(layout=(nx + nu, 1))

for i in 1:nx
    plot!(ref_plt, df[long_range, :t], map(xk -> xk[i], reference_workset.x), labels="x$(i)", subplot=i, ls=:solid)
end

for i in 1:nz
    plot!(ref_plt, df[long_range, :t], map(zk -> zk[i], zs), labels="z$(i)", subplot=i, ls=:solid)
end

for i in 1:nu
    plot!(ref_plt, df[short_range, :t], map(zk -> zk[i], us), labels="u$(i)", subplot=i + nx, ls=:solid)
end

display(ref_plt)
readline() =#

## Model
model, parameters = UpperLevel.initialize_optimization(nx, nw, nv, nθ, N)

smoothing_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(smoothing_workset, P0, x0)

sensitivity_workset = MHE.Workset{Float64}(nx, nw, nv, nθ, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(nx, nθ))

J = 0

for iter in 1:50
    system = MHE.System{Float64}(E(θ), A(θ), G, C, Q, R)

    # Inner problem solve
    MHE.smoothen(smoothing_workset, system, zs, cs)

    if iter == 1
        global J = evaluate(P0, Q, R, smoothing_workset.x, smoothing_workset.w, smoothing_workset.v)
    end

    # Inner problem sensitivity
    MHE.smoothen(
        sensitivity_workset,
        system,
        [zeros(nz, nθ) for _ in 1:N+1],
        [dfdθ(smoothing_workset.x[k], smoothing_workset.x[k+1]) for k in 1:N],
        [dλfdxθ(smoothing_workset.λ[k], smoothing_workset.x[k], smoothing_workset.x[k+1]) for k in 1:N]
    )

    # Outer problem solve
    UpperLevel.update_optimization!(parameters, smoothing_workset, sensitivity_workset, P0, Q, R)
    UpperLevel.JuMP.optimize!(model)

    terminate = false

    for α in exp.(-0:-1:-11)
        new_θ = θ + α * (UpperLevel.JuMP.value.(parameters.θ) - θ)
        test_system = MHE.System{Float64}(E(new_θ), A(new_θ), G, C, Q, R)

        MHE.smoothen(smoothing_workset, test_system, zs, cs)

        new_J = evaluate(P0, Q, R, smoothing_workset.x, smoothing_workset.w, smoothing_workset.v)
        display(new_J)

        if new_J <= J
            terminate = false
            θ .= new_θ
            global J = new_J
            break
        else
            terminate = true
        end
    end

    terminate && break

    # Visualization
    plt = plot(layout=(nx, 1))

    for i in 1:nz
        plot!(plt, ylabel="Δz$i", subplot=i)
        plot!(plt, df[long_range, :t], map(zk -> zk[i], zs), labels="z", subplot=i, ls=:solid)
    end

    for i in 1:nx
        plot!(plt, ylabel="x$i", subplot=nz + i)
        plot!(plt, df[long_range, :t], map(xk -> xk[i], reference_workset.x), labels="pre", subplot=i, ls=:dash)
        plot!(plt, df[long_range, :t], map(xk -> xk[i], smoothing_workset.x), labels="post", subplot=i, ls=:dash)
    end

    for i in 1:nθ
        @printf("θ[%d]: %f\n", i, θ[i])
    end

    display(plt)
end
