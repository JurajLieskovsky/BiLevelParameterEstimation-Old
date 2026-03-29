using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff
using Printf

include("MHE.jl")
using .MHE

include("JMHE.jl")
using .JMHE

include("UpperLevel.jl")
using .UpperLevel

# Dimensions
nx = 4
nu = 2
nz = 2
nθ = 6

nw = 2
nv = nz

nq = Int(nx / 2)

# Dynamics
E = diagm([2.0, 1.0, 5.0, 6.0])
# E = Matrix{Float64}(I, nx, nx)

h = 1e0
A(θ) = Matrix{Float64}(I, nx, nx) + h * [
    zeros(nq, nq) Matrix{Float64}(I, nq, nq);
    -[θ[1] θ[3] θ[4] θ[6]; θ[3] θ[2] θ[6] θ[5]]
]
# dfdθ(x) = vcat(zeros(2, 2), -h * diagm(x[3:4]))
dfdθ(x) = ForwardDiff.jacobian(θ_ -> A(θ_) * x, zeros(nθ))

@assert begin
    θ_rand = rand(nθ)
    x_rand = rand(nx)

    t1 = isapprox(ForwardDiff.jacobian(θ_ -> A(θ_) * x_rand, θ_rand), dfdθ(x_rand))
    t2 = isapprox(A(zeros(nθ)) * x_rand + dfdθ(x_rand) * θ_rand, A(θ_rand) * x_rand)
    t1 & t2
end

B = vcat(zeros(nq, nu), Matrix{Float64}(I, nq, nu))
C = hcat(Matrix{Float64}(I, nz, nq), zeros(nz, nq))
G = vcat(zeros(nq, nw), Matrix{Float64}(I, nq, nw))

# Noise model
Q = 1e5 * Matrix{Float64}(I, nw, nw)
R = 1e4 * Matrix{Float64}(I, nv, nv)

# Simulation
N = 500
θ = [1.0, 1.0, 0.05, 2.0, 2.0, 0.01]

@assert all(abs.(eigen(A(θ)).values) .<= 1)

## initial conditions
### System
x = [0, 1e-1, 0, 0]
z = C * x + cholesky(inv(R)).L * randn(nv)

### Estimation
S0 = 0 * Matrix{Float64}(I, nθ, nθ)
P0 = 1e2 * Matrix{Float64}(I, nx, nx)
M0 = zeros(nx, nθ)

θ0 = zeros(nθ)
x0 = copy(x)

chirp(t, f0, f1, T) = sin(2 * pi * (f0 * t + 0.5 * (f1 - f0) / T * t^2))

## Rollout
xs = [zeros(nx) for _ in 1:N+1]
cs = [zeros(nx) for _ in 1:N]
zs = [zeros(nz) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

for k in 1:N
    # System step
    c = B * [1e-1 * chirp((k - 1) / N, 0, 10, 1), 1e-1 * chirp((k - 10) / N, 0, 10, 1)]
    x .= E \ (A(θ) * x + c + G * cholesky(inv(Q)).L * randn(nw))
    z .= C * x + cholesky(inv(R)).L * randn(nv)

    # Data copy
    xs[k+1] .= x
    cs[k] .= c
    zs[k+1] .= z
end

## Non-parametric Smoother (reference)
reference_system = MHE.System{Float64}(E, A(θ), G, C, Q, R)
reference_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(reference_workset, P0, x0)

MHE.smoothen(reference_workset, reference_system, zs, cs)

## Non-parametric Smoother (reference) with inverse
ref_system = MHE.System{Float64}(Matrix{Float64}(I, nx, nx), inv(E) * A(θ), inv(E) * G, C, Q, R)
ref_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(ref_workset, P0, x0)

MHE.smoothen(ref_workset, ref_system, zs, map(c -> inv(E) * c, cs))

# Objective evaluation utility
function evaluate(P0, Q, R, x, w, v)
    (x[1] - x0)' * P0 * (x[1] - x0) + mapreduce(wk -> wk' * Q * wk, +, w) + mapreduce(vk -> vk' * R * vk, +, v)
end
#=
# Bilevel optimization
θ_optimal = zeros(nθ)

## Model
model, parameters = UpperLevel.initialize_optimization(nx, nw, nv, nθ, N)

smoothing_workset = MHE.Workset{Float64}(nx, nw, nv, N)
MHE.set_initial_conditions(smoothing_workset, P0, x0)

sensitivity_workset = MHE.Workset{Float64}(nx, nw, nv, nθ, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(nx, nθ))

J = 0

for iter in 1:20
    system = MHE.System{Float64}(E, A(θ_optimal), G, C, Q, R)

    # Inner problem solve
    MHE.smoothen(smoothing_workset, system, zs, cs)

    if iter == 1
        global J = evaluate(P0, Q, R, smoothing_workset.x, smoothing_workset.w, smoothing_workset.v)
    end

    # Inner problem sensitivity
    MHE.smoothen(sensitivity_workset, system, [zeros(nz, nθ) for _ in 1:N+1], [dfdθ(smoothing_workset.x[k]) for k in 1:N])

    # Outer problem solve
    UpperLevel.update_optimization!(parameters, smoothing_workset, sensitivity_workset, P0, Q, R)
    UpperLevel.JuMP.optimize!(model)

    terminate = false

    for α in exp.(-0:-1:-10)
        new_θ = θ + α * (UpperLevel.JuMP.value.(parameters.θ) - θ)
        test_system = MHE.System{Float64}(E, A(new_θ), G, C, Q, R)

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
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smoothing_workset.x, xs), labels="Opt", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], reference_workset.x, xs), labels="Ref", subplot=i, ls=:dash)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], ref_workset.x, xs), labels="Ref", subplot=i, ls=:dash)
    end

    for i in 1:nθ
        @printf("θ[%d]: accurate: %f, estimated %f\n", i, θ[i], θ_optimal[i])
    end

    display(plt)
end
=#

plt = plot(layout=(nx, 1))

for i in 1:nx
    plot!(plt, ylabel="Δx_$i", subplot=i)

    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], reference_workset.x, xs), labels="Ref", subplot=i, ls=:dash)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], ref_workset.x, xs), labels="Ref", subplot=i, ls=:dash)

    # plot!(plt, map(xk -> xk[i], reference_workset.x), labels="Ref", subplot=i, ls=:dash)
    # plot!(plt, map(xk -> xk[i], ref_workset.x), labels="Ref", subplot=i, ls=:dash)
    # plot!(plt, map(xk -> xk[i], xs), labels="Real", subplot=i, ls=:dash)
end

display(plt)
