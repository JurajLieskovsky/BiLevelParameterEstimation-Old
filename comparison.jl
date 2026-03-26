using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff
using JuMP

import Ipopt

using CartPoleODE

include("MHE.jl")
using .MHE

include("JMHE.jl")
using .JMHE

# Parameters of the cart-pole system
cartpole = CartPoleODE.Model(9.81, 1, 0.1, 0.2)

# Linearized dynamics
"""RK4 integration with zero-order hold on u"""
function dynamics(x, u)
    h = 1e-2
    f1 = CartPoleODE.f(cartpole, x, u)
    f2 = CartPoleODE.f(cartpole, x + 0.5 * h * f1, u)
    f3 = CartPoleODE.f(cartpole, x + 0.5 * h * f2, u)
    f4 = CartPoleODE.f(cartpole, x + h * f3, u)
    return x + (h / 6.0) * (f1 + 2 * f2 + 2 * f3 + f4)
end

x_eq = zeros(CartPoleODE.nx)
u_eq = zeros(CartPoleODE.nu)

A = ForwardDiff.jacobian(x_k -> dynamics(x_k, u_eq), x_eq)
B = ForwardDiff.jacobian(u_k -> dynamics(x_eq, u_k), u_eq)

G = vcat(zeros(2, 2), Matrix{Float64}(I, 2, 2))
C = hcat(Matrix{Float64}(I, 2, 2), zeros(2, 2))

θ = 1e-2 * ones(2)
X = copy(G)
Y = zeros(2, 2)

# Noise model
Q = 1e5 * Matrix{Float64}(I, 2, 2)
R = 1e4 * Matrix{Float64}(I, 2, 2)

# Simulation
N = 500

## initial conditions
### System
x = [0, 1e-1 * pi, 0, 0]
z = C * x

### Estimation
S0 = 0 * Matrix{Float64}(I, 2, 2)
P0 = 1e4 * Matrix{Float64}(I, 4, 4)
M0 = zeros(4, 2)

θ0 = zeros(2)
x0 = x + [1e-2, 1e-2 * pi, 0, 0]

## Rollout
xs = [zeros(CartPoleODE.nx) for _ in 1:N+1]
us = [zeros(CartPoleODE.nu) for _ in 1:N]
zs = [zeros(2) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

for k in 1:N
    # System step
    u = [1e-2]
    x .= A * x + B * u + G * cholesky(inv(Q)).L * randn(2) + X * θ
    z .= C * x + cholesky(inv(R)).L * randn(2)

    # Data copy
    xs[k+1] .= x
    us[k] .= u
    zs[k+1] .= z
end

# Bilevel optimization
struct OptimizationParameters
    θ
    P0
    Q
    R
    x̄
    w̄
    v̄
    dxdθ
    dwdθ
    dvdθ
end

function initialize_optimization(nx, nw, nv, nθ)
    model = JuMP.Model(Ipopt.Optimizer)

    @variable(model, P0[1:nx,1:nx] in Parameter(0.0))
    @variable(model, Q[1:nw, 1:nw] in Parameter(0.0))
    @variable(model, R[1:nv, 1:nv] in Parameter(0.0))

    @variable(model, x̄[1:nx] in Parameter(0.0))
    @variable(model, w̄[1:nw, 1:N] in Parameter(0.0))
    @variable(model, v̄[1:nv, 1:N+1] in Parameter(0.0))

    @variable(model, dxdθ[1:nx, 1:nθ] in Parameter(0.0))
    @variable(model, dwdθ[1:nw, 1:nθ, 1:N] in Parameter(0.0))
    @variable(model, dvdθ[1:nv, 1:nθ, 1:N+1] in Parameter(0.0))

    @variable(model, θ[1:2])

    x0 = x̄ + dxdθ * θ
    w = [w̄[:, k] + dwdθ[:, :, k] * θ for k in 1:N]
    v = [v̄[:, k] + dvdθ[:, :, k] * θ for k in 1:N+1]

    @objective(model, Min, (x0 - x0)' * P0 * (x0 - x0) + sum(w[k]' * Q * w[k] for k in 1:N) + sum(v[k]' * R * v[k] for k in 1:N+1))

    parameters = OptimizationParameters(θ, P0, Q, R, x̄, w̄, v̄, dxdθ, dwdθ, dvdθ)

    return model, parameters
end

function update_optimization!(parameters, pre_workset, sensitivity_workset, P0, Q, R)
    set_parameter_value.(parameters.P0, P0)
    set_parameter_value.(parameters.Q, Q)
    set_parameter_value.(parameters.R, R)

    set_parameter_value.(parameters.x̄, pre_workset.x[1])
    set_parameter_value.(parameters.dxdθ, sensitivity_workset.x[1])

    for k in 1:N
        set_parameter_value.(parameters.w̄[:, k], pre_workset.w[k])
        set_parameter_value.(parameters.dwdθ[:, :, k], sensitivity_workset.w[k])
    end

    for k in 1:N+1
        set_parameter_value.(parameters.v̄[:, k], pre_workset.v[k])
        set_parameter_value.(parameters.dvdθ[:, :, k], sensitivity_workset.v[k])
    end
end

# Model
model, parameters = initialize_optimization(4, 2, 2, 2)

## Initial smoother solve
pre_system = MHE.System{Float64}(A, G, C, Q, R)
pre_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, N)
MHE.set_initial_conditions(pre_workset, P0, x0)

MHE.smoothen(pre_workset, pre_system, zs, map(u_k -> B * u_k, us))

## Sensitivity with respect to θ
sensitivity_system = MHE.System{Float64}(A, G, C, Q, R)
sensitivity_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, 2, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(4, 2))

MHE.smoothen(sensitivity_workset, sensitivity_system, [-Y for _ in 1:N+1], [X for _ in 1:N])

## Optimization over θ
update_optimization!(parameters, pre_workset, sensitivity_workset, P0, Q, R)
optimize!(model)

θ_optimal = value.(parameters.θ)
x_optimal = map((x, dxdθ) -> x + dxdθ * θ_optimal, pre_workset.x, sensitivity_workset.x)

# Joint smoother
jsmth_system = JMHE.System{Float64}(A, G, X, C, Y, Q, R)
jsmth_workset = JMHE.Workset{Float64}(2, CartPoleODE.nx, 2, N)
JMHE.set_initial_conditions(jsmth_workset, S0, P0, M0, x0, θ0)

JMHE.smoothen(jsmth_workset, jsmth_system, zs, map(u_k -> B * u_k, us))

# Non-parametric Smoother (reference)
smth_system = MHE.System{Float64}(A, G, C, Q, R)
smth_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, N)
MHE.set_initial_conditions(smth_workset, P0, x0)

MHE.smoothen(smth_workset, smth_system, zs, map(u_k -> B * u_k + X * θ, us))

# Visualization
plt = plot(layout=(6, 1))

for i in 1:4
    plot!(plt, ylabel="Δx$i", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], jsmth_workset.x, xs), labels="Joint", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], x_optimal, xs), labels="Bilevel", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smth_workset.x, xs), labels="Ref", subplot=i)
end

for i in 1:2
    plot!(plt, ylabel="Δθ$i", subplot=4 + i)
    hline!(plt, [jsmth_workset.θ[i] - θ[i]], label="Joint", subplot=4 + i)
    hline!(plt, [θ_optimal[i] - θ[i]], label="Bilevel", subplot=4 + i)
end

display(plt)
