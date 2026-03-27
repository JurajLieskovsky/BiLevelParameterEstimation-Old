using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff

include("MHE.jl")
using .MHE

include("JMHE.jl")
using .JMHE

include("UpperLevel.jl")
using .UpperLevel

h = 1e-1
A(θ) = Matrix{Float64}(I, 4, 4) + h * [zeros(2, 2) Matrix{Float64}(I, 2, 2); -Matrix{Float64}(I, 2, 2) -diagm(θ)]
dfdθ(x) = vcat(zeros(2, 2), -h * diagm(x[3:4]))

@assert begin
    θ_rand = rand(2)
    x_rand = rand(4)

    t1 = isapprox(ForwardDiff.jacobian(θ_ -> A(θ_) * x_rand, θ_rand), dfdθ(x_rand))
    t2 = isapprox(A(zeros(2)) * x_rand + dfdθ(x_rand) * θ_rand, A(θ_rand) * x_rand)
    t1 & t2
end

B = vcat(zeros(2, 2), Matrix{Float64}(I, 2, 2))
C = hcat(Matrix{Float64}(I, 2, 2), zeros(2, 2))
G = vcat(zeros(2, 2), Matrix{Float64}(I, 2, 2))

# Noise model
Q = 1e5 * Matrix{Float64}(I, 2, 2)
R = 1e4 * Matrix{Float64}(I, 2, 2)

# Simulation
N = 500
θ = ones(2)

## initial conditions
### System
x = [0, 1e-1, 0, 0]
z = C * x

### Estimation
S0 = 0 * Matrix{Float64}(I, 2, 2)
P0 = 1e4 * Matrix{Float64}(I, 4, 4)
M0 = zeros(4, 2)

θ0 = zeros(2)
x0 = x + [1e-2, 1e-2 * pi, 0, 0]

## Rollout
xs = [zeros(4) for _ in 1:N+1]
us = [zeros(2) for _ in 1:N]
zs = [zeros(2) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

for k in 1:N
    # System step
    u = [1e-2, 1e-3]
    x .= A(θ) * x + B * u + G * cholesky(inv(Q)).L * randn(2)
    z .= C * x + cholesky(inv(R)).L * randn(2)

    # Data copy
    xs[k+1] .= x
    us[k] .= u
    zs[k+1] .= z
end

## Non-parametric Smoother (reference)
smth_system = MHE.System{Float64}(A(θ), G, C, Q, R)
smth_workset = MHE.Workset{Float64}(4, 2, 2, N)
MHE.set_initial_conditions(smth_workset, P0, x0)

MHE.smoothen(smth_workset, smth_system, zs, map(u_k -> B * u_k, us))

# Bilevel optimization
θ_optimal = zeros(2)

## One solve with initial guess parameters
before_system = MHE.System{Float64}(A(θ_optimal), G, C, Q, R)
before_workset = MHE.Workset{Float64}(4, 2, 2, N)
MHE.set_initial_conditions(before_workset, P0, x0)

## Model
model, parameters = UpperLevel.initialize_optimization(4, 2, 2, 2, N)

for i in 1:11
    # Initial smoother solve
    pre_system = MHE.System{Float64}(A(θ_optimal), G, C, Q, R)
    pre_workset = MHE.Workset{Float64}(4, 2, 2, N)
    MHE.set_initial_conditions(pre_workset, P0, x0)

    MHE.smoothen(pre_workset, pre_system, zs, map(u_k -> B * u_k, us))

    # Sensitivity with respect to θ
    sensitivity_system = MHE.System{Float64}(A(θ_optimal), G, C, Q, R)
    sensitivity_workset = MHE.Workset{Float64}(4, 2, 2, 2, N)
    MHE.set_initial_conditions(sensitivity_workset, P0, zeros(4, 2))

    MHE.smoothen(sensitivity_workset, sensitivity_system, [zeros(2, 2) for _ in 1:N+1], [dfdθ(pre_workset.x[k]) for k in 1:N])

    # Optimization over θ
    UpperLevel.update_optimization!(parameters, pre_workset, sensitivity_workset, P0, Q, R)
    UpperLevel.JuMP.optimize!(model)

    θ_optimal .= UpperLevel.JuMP.value.(parameters.θ)
    display(θ_optimal)

    # Visualization
    plt = plot(layout=(6, 1))

    x_optimal = map((x, dxdθ) -> x + dxdθ * θ_optimal, pre_workset.x, sensitivity_workset.x)

    for i in 1:4
        plot!(plt, ylabel="Δx$i", subplot=i)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], before_workset.x, xs), labels="Initial", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], x_optimal, xs), labels="Optimized", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smth_workset.x, xs), labels="Ref", subplot=i, ls=:dash)
    end

    for i in 1:2
        plot!(plt, ylabel="Δθ$i", subplot=4 + i)
        hline!(plt, [θ[i]], label="Real", subplot=4 + i)
        hline!(plt, [θ_optimal[i]], label="Optimized", subplot=4 + i)
    end

    display(plt)
end
