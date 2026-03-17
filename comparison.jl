using Revise
using LinearAlgebra
using ForwardDiff
using Plots

using CartPoleODE

include("IF.jl")
using .IF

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
Y = zeros(2,2)

# Noise model
Q = 1e5 * Matrix{Float64}(I, 2, 2)
R = 1e4 * Matrix{Float64}(I, 2, 2)

# Simulation
N = 500
x = [0, 1e-1 * pi, 0, 0]

## Observer initialization
P0 = 1e4 * Matrix{Float64}(I, 4, 4)
x0 = x + [1e-2, 1e-2 * pi, 0, 0]

P = copy(P0)
p = P0 * x0

### Information filter
PIF = copy(P0)
xIF = copy(x0)

### Moving horizon estimator
M = 10
mhe_system = MHE.System{Float64}(A, G, C, Q, R)
mhe_workset = MHE.Workset{Float64}(CartPoleODE.nx, M)

### Joint filter
system = JMHE.System{Float64}(A, G, X, C, Y, Q, R)
workset = JMHE.Workset{Float64}(2, CartPoleODE.nx, N)

S0 = 0 * Matrix{Float64}(I, 2, 2)
M0 = zeros(4, 2)
θ0 = zeros(2)

workset.S .= S0
workset.P .= P0
workset.M .= M0

workset.s .= 0
workset.p .= P0 * x0

## Initial correction
z = C * x + cholesky(inv(R)).L * randn(2)
IF.correct!(xIF, PIF, C, R, z)

JMHE.correct!(workset, system, z)

## Rollout
xs = [zeros(CartPoleODE.nx) for _ in 1:N+1]
us = [zeros(CartPoleODE.nu) for _ in 1:N]
zs = [zeros(2) for _ in 1:N+1]

xIFs = [zeros(CartPoleODE.nx) for _ in 1:N+1]
xMHEs = [zeros(CartPoleODE.nx) for _ in 1:N+1]
xJMHEs = [zeros(CartPoleODE.nx) for _ in 1:N+1]

θJMHEs = [zeros(CartPoleODE.nx) for _ in 1:N+1]

zs[1] .= z
xs[1] .= x

xIFs[1] .= xIF

θJMHEs[1], xJMHEs[1] = JMHE.recover_estimate(workset)

for k in 1:N
    # System step
    u = [1e-2]
    x .= A * x + B * u + G * cholesky(inv(Q)).L * randn(2) + G * θ
    z .= C * x + cholesky(inv(R)).L * randn(2)

    # IF step
    IF.predict!(xIF, PIF, A, G, Q, B * u + G * θ)
    IF.correct!(xIF, PIF, C, R, z)

    # JMHE step
    JMHE.predict!(workset, system, B * u)
    JMHE.correct!(workset, system, z)

    # Data copy
    xs[k+1] .= x
    us[k] .= u
    zs[k+1] .= z

    xIFs[k+1] .= xIF
    θJMHEs[k+1], xJMHEs[k+1] = JMHE.recover_estimate(workset)

    # MHE
    if k < M
        MHE.smoothen(mhe_workset, mhe_system, P0, x0, zs[1:k+1], map(uk -> B * uk + G * θ, us[1:k]))
    elseif k == M
        res = MHE.smoothen(mhe_workset, mhe_system, P0, x0, zs[1:k+1], map(uk -> B * uk + G * θ, us[1:k]))
        p .= res[1]
        P .= res[2]
        xMHEs[1] .= mhe_workset.x[1]
    else
        res = MHE.smoothen(mhe_workset, mhe_system, P, P \ p, zs[k+1-M:k+1], map(uk -> B * uk + G * θ, us[k+1-M:k]))
        p .= res[1]
        P .= res[2]
        xMHEs[k+1-M] .= mhe_workset.x[1]
    end
end

for k in 0:M
    xMHEs[N+1-k] .= mhe_workset.x[M+1-k]
end

## Smoother
post_system = MHE.System{Float64}(A, G, C, Q, R)
post_workset = MHE.Workset{Float64}(CartPoleODE.nx, N)

MHE.smoothen(post_workset, post_system, P0, x0, zs, map(u_k -> B * u_k + G * θ, us))

## Joint smoother
joint_system = JMHE.System{Float64}(A, G, X, C, Y, Q, R)
joint_workset = JMHE.Workset{Float64}(2, CartPoleODE.nx, N)

JMHE.smoothen(joint_workset, joint_system, S0, P0, M0, x0, θ0, zs, map(u_k -> B * u_k, us))

## Visualization
plt = plot(layout=(6, 1))

for i in 1:4
    plot!(plt, ylabel="Δx$i", subplot=i)
    # plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], xIFs, xs), labels="IF", subplot=i)
    # plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], xMHEs, xs), labels="MHE", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], post_workset.x, xs), labels="SMTH", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], xJMHEs, xs), labels="JMHE", subplot=i)
    plot!(plt, map((x̂k, xk) -> x̂k[i] - xk[i], joint_workset.x, xs), labels="JSMTH", subplot=i)
end

for i in 1:2
    plot!(plt, ylabel="Δθ$i", subplot=4+i)
    plot!(plt, map(θk -> θk[i] - θ[i], θJMHEs), label="JMHE", subplot=4+i)
    hline!(plt, [joint_workset.θ[i] - θ[i]], label="JSMTH", subplot=4+i)
end

display(plt)

