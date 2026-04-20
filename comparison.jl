using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff
using Printf
using Parameters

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
Q = 1e4 * Matrix{Float64}(I, nw, nw)
R = 1e6 * Matrix{Float64}(I, nv, nv)

# Simulation
N = 5000

## initial conditions
### System
x = [0.0, 0, 0, 0]
z = C * x + cholesky(inv(R)).L * randn(nv)

### Estimation
S0 = 0 * Matrix{Float64}(I, nθ, nθ)
P0 = 1e2 * Matrix{Float64}(I, nx, nx)
M0 = zeros(nx, nθ)

θ0 = zeros(nθ)
x0 = copy(x)

chirp(t, f0, f1, T) = cos(2 * pi * (f0 * t + 0.5 * (f1 - f0) / T * t^2))

## Rollout
xs = [zeros(nx) for _ in 1:N+1]
us = [zeros(nu) for _ in 1:N]
zs = [zeros(nz) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

for k in 1:N
    # System step
    u = [1e0 * chirp((k - 1) / N, 0, 30, 1), 0]
    x .= E(θ) \ (A(θ) * x + B * u + G * cholesky(inv(Q)).L * randn(nw))
    z .= C * x + cholesky(inv(R)).L * randn(nv)

    # Data copy
    xs[k+1] .= x
    us[k] .= u
    zs[k+1] .= z
end

cs = map(u -> B * u, us)

# Objective evaluation utility
function evaluate(P0, Q, R, x, w, v)
    0.5 * (x[1] - x0)' * P0 * (x[1] - x0) + 0.5 * mapreduce(wk -> wk' * Q * wk, +, w) + 0.5 * mapreduce(vk -> vk' * R * vk, +, v)
end

# Non-parametric Smoother (reference)
reference_system = MHE.System{Float64}(E(θ), A(θ), G, C, Q, R)
reference_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(reference_workset, P0, x0)

MHE.smoothen(reference_workset, reference_system, zs, cs)

ref_plt = plot(layout=(nx+nu, 1))

for i in 1:nx
    plot!(ref_plt, ylabel="x$i", subplot=i)
    plot!(ref_plt, map(xk -> xk[i], xs), labels="Real", subplot=i, ls=:solid)
    plot!(ref_plt, map(xk -> xk[i], reference_workset.x), labels="Ref", subplot=i, ls=:solid)
end

for i in 1:nu
    plot!(ref_plt, ylabel="u$i", subplot=i)
    plot!(ref_plt, map(xk -> xk[i], us), labels="Real", subplot=nx+i, ls=:solid)
end

display(ref_plt)
readline()

# Bilevel optimization
θ_optimal = [1.0, 0.5, 1000, 500, 0.0, 0.0]

model, parameters = UpperLevel.initialize_optimization(nx, nw, nv, nθ, N)

smoothing_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(smoothing_workset, P0, x0)

sensitivity_workset = MHE.Workset{Float64}(nx, nw, nv, nθ, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(nx, nθ))

J = 0

for iter in 1:50
    system = MHE.System{Float64}(E(θ_optimal), A(θ_optimal), G, C, Q, R)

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
            θ_optimal .= new_θ
            global J = new_J
            break
        else
            terminate = true
        end
    end

    terminate && break

    # Visualization
    plt = plot(layout=(nx, 1))

    for i in 1:nx
        plot!(plt, ylabel="Δx_$i", subplot=i)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], reference_workset.x, xs), labels="Ref", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smoothing_workset.x, xs), labels="Opt", subplot=i, ls=:solid)
    end

    for i in 1:nθ
        @printf("θ[%d]: accurate: %f, estimated %f\n", i, θ[i], θ_optimal[i])
    end

    display(plt)
end
