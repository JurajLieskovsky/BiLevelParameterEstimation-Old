using Revise
using LinearAlgebra
using ForwardDiff
using Plots
using ForwardDiff
using JuMP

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

## Non-parametric Smoother
smth_system = MHE.System{Float64}(A, G, C, Q, R)
smth_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, N)
MHE.set_initial_conditions(smth_workset, P0, x0)

MHE.smoothen(smth_workset, smth_system, zs, map(u_k -> B * u_k + X * θ, us))

# Algorithmic Sensitivity
## Initial smoother solve
pre_system = MHE.System{Float64}(A, G, C, Q, R)
pre_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, N)
MHE.set_initial_conditions(pre_workset, P0, x0)

MHE.smoothen(pre_workset, pre_system, zs, map(u_k -> B * u_k, us))

## Sensitivity with respect to θ
sensitivity_system = MHE.System{Float64}(A, G, C, Q, R)
sensitivity_workset = MHE.Workset{Float64}(CartPoleODE.nx, 2, 2, 2, N)
MHE.set_initial_conditions(sensitivity_workset, P0, zeros(4,2))

MHE.smoothen(sensitivity_workset, sensitivity_system, [-Y for _ in 1:N+1], [X for _ in 1:N])

## Optimization over θ
# using OSQP
using Clarabel
model = JuMP.Model(Clarabel.Optimizer)

@variable(model, θ_opt[1:2])

x_opt = map((x,dxdθ) -> x + dxdθ * θ_opt, pre_workset.x, sensitivity_workset.x)
w_opt = map((w,dwdθ) -> w + dwdθ * θ_opt, pre_workset.w, sensitivity_workset.w)
v_opt = map((v,dvdθ) -> v + dvdθ * θ_opt, pre_workset.v, sensitivity_workset.v)

@objective(model, Min, (x_opt[1] - x0)' * P0 * (x_opt[1] - x0) + sum(w_opt[k]' * Q * w_opt[k] for k in 1:N) + sum(v_opt[k]' * R * v_opt[k] for k in 1:N+1))

optimize!(model)

x_res = value.(x_opt)
w_res = value.(w_opt)
v_res = value.(v_opt)

# Autodiff sensitivity
#= function Smoother(P0, x0, zs, us, θ, i)
    smth_workset = MHE.Workset{eltype(θ)}(CartPoleODE.nx, 2, 2, N)
    MHE.set_initial_conditions(smth_workset, P0, x0)
    MHE.smoothen(smth_workset, smth_system, zs, map(u_k -> B * u_k + X * θ, us))
    return smth_workset.x[i]
end =#

# Sensitivity check
#= max_error = 0

for i in 1:N+1
    jac_x = ForwardDiff.jacobian(θ -> Smoother(P0, x0, zs, us, θ, i), zeros(2))
    global max_error = max(max_error,maximum(abs.(jac_x - sensitivity_workset.x[i])))
end

display(max_error) =#

## Joint smoother
jsmth_system = JMHE.System{Float64}(A, G, X, C, Y, Q, R)
jsmth_workset = JMHE.Workset{Float64}(2, CartPoleODE.nx, 2, N)
JMHE.set_initial_conditions(jsmth_workset, S0, P0, M0, x0, θ0)

JMHE.smoothen(jsmth_workset, jsmth_system, zs, map(u_k -> B * u_k, us))

## Visualization
plt = plot(layout=(6, 1))

for i in 1:4
    plot!(plt, ylabel="Δx$i", subplot=i)
    # plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], smth_workset.x, xs), labels="SMTH", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], jsmth_workset.x, xs), labels="JSMTH", subplot=i)
    # plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], pre_workset.x, xs), labels="PRE", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], x_res, xs), labels="POST", subplot=i)
end

for i in 1:2
    plot!(plt, ylabel="Δθ$i", subplot=4 + i)
    hline!(plt, [jsmth_workset.θ[i] - θ[i]], label="JSMTH", subplot=4 + i)
    hline!(plt, [value(θ_opt[i]) - θ[i]], label="POST", subplot=4 + i)
end

display(plt)

# Process back-substitution check
max_error = 0

for k in 1:N
    res = A * smth_workset.x[k] + B * us[k] + G * smth_workset.w[k] + X * θ - smth_workset.x[k+1]
    global max_error = max(max_error, maximum(abs.(res)))
end

display(max_error)

# Measurement back-substitution check
for k in 1:N
    res = C * smth_workset.x[k] + smth_workset.v[k] - zs[k]
    global max_error = max(max_error, maximum(abs.(res)))
end

display(max_error)

