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
cs = [zeros(4) for _ in 1:N]
zs = [zeros(2) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

for k in 1:N
    # System step
    c = B * [1e-2, 1e-3]
    x .= A(θ) * x + c + G * cholesky(inv(Q)).L * randn(2)
    z .= C * x + cholesky(inv(R)).L * randn(2)

    # Data copy
    xs[k+1] .= x
    cs[k] .= c
    zs[k+1] .= z
end

## Non-parametric Smoother (reference)
smth_system = MHE.System{Float64}(A(θ), G, C, Q, R)
smth_workset = MHE.Workset{Float64}(4, 2, 2, N)
MHE.set_initial_conditions(smth_workset, P0, x0)

MHE.smoothen(smth_workset, smth_system, zs, cs)

# Bilevel optimization
θ_optimal = zeros(2)

function evaluate(P0, Q, R, x, w, v)
    (x[1] - x0)' * P0 * (x[1] - x0) + mapreduce(wk -> wk' * Q * wk, +, w) + mapreduce(vk -> vk' * R * vk, +, v)
end

## One solve with initial guess parameters
before_system = MHE.System{Float64}(A(θ_optimal), G, C, Q, R)
before_workset = MHE.Workset{Float64}(4, 2, 2, N)
MHE.set_initial_conditions(before_workset, P0, x0)
MHE.smoothen(before_workset, before_system, zs, cs)

J = evaluate(P0, Q, R, before_workset.x, before_workset.w, before_workset.v) 
display(J)

## Model
model, parameters = UpperLevel.initialize_optimization(4, 2, 2, 2, N)

smoothing_workset = MHE.Workset{Float64}(4, 2, 2, N)
MHE.set_initial_conditions(smoothing_workset, P0, x0)

sensitivity_workset = MHE.Workset{Float64}(4, 2, 2, 2, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(4, 2))

for i in 1:11
    system = MHE.System{Float64}(A(θ_optimal), G, C, Q, R)

    # Inner problem solve
    MHE.smoothen(smoothing_workset, system, zs, cs)

    # Inner problem sensitivity
    MHE.smoothen(sensitivity_workset, system, [zeros(2, 2) for _ in 1:N+1], [dfdθ(smoothing_workset.x[k]) for k in 1:N])

    # Outer problem solve
    UpperLevel.update_optimization!(parameters, smoothing_workset, sensitivity_workset, P0, Q, R)
    UpperLevel.JuMP.optimize!(model)

    terminate = false

    for α in exp.(-0:-1:-10)
        new_θ = θ + α * (UpperLevel.JuMP.value.(parameters.θ) - θ)
        test_system = MHE.System{Float64}(A(new_θ), G, C, Q, R)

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
    plt = plot(layout=(6, 1))

    for i in 1:4
        plot!(plt, ylabel="Δx_$i", subplot=i)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], before_workset.x, xs), labels="Init", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smoothing_workset.x, xs), labels="Opt", subplot=i, ls=:solid)
        plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smth_workset.x, xs), labels="Ref", subplot=i, ls=:dash)
    end

    for i in 1:2
        plot!(plt, ylabel="Δθ_$i", subplot=4 + i)
        hline!(plt, [θ[i]], label="Ref", subplot=4 + i)
        hline!(plt, [θ_optimal[i]], label="Opt", subplot=4 + i)
    end

    display(plt)
end
