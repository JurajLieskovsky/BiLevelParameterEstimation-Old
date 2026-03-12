using LinearAlgebra
using ForwardDiff
using Plots

using CartPoleODE

include("KF.jl")
using .KF

include("IF.jl")
using .IF

include("MHE.jl")
using .MHE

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

# Noise model
Σw = 1e-5 * Matrix{Float64}(I, 2, 2)
Σv = 1e-4 * Matrix{Float64}(I, 2, 2)

# Simulation
N = 500
x = [0, 1e-1 * pi, 0, 0]

## Observer initialization
PKF = 1e-4 * Matrix{Float64}(I, 4, 4)
xKF = x + [1e-2, 1e-2 * pi, 0, 0]

PIF = inv(PKF)
xIF = copy(xKF)

P = inv(PKF)
p = P * xKF

## Initial correction
z = C * x + cholesky(Σv).L * randn(2)
KF.correct!(xKF, PKF, C, Σv, z)
IF.correct!(xIF, PIF, C, inv(Σv), z)
MHE.correct!(p, P, C, inv(Σv), z)

## Rollout
xs = zeros(N + 1, CartPoleODE.nx)
xKFs = zeros(N + 1, CartPoleODE.nx)
xIFs = zeros(N + 1, CartPoleODE.nx)
xMHEs = zeros(N + 1, CartPoleODE.nx)

xs[1, :] .= x
xKFs[1, :] .= xKF
xIFs[1, :] .= xIF
xMHEs[1, :] .= P \ p

for k in 1:N
    # System step
    u = zeros(CartPoleODE.nu)
    x .= A * x + B * u + G * cholesky(Σw).L * randn(2)
    z .= C * x + cholesky(Σv).L * randn(2)

    # KF step
    KF.predict!(xKF, PKF, A, G, Σw, B * u)
    KF.correct!(xKF, PKF, C, Σv, z)

    # IF step
    IF.predict!(xIF, PIF, A, G, inv(Σw), B * u)
    IF.correct!(xIF, PIF, C, inv(Σv), z)

    # MHE step
    MHE.predict!(p, P, A, G, inv(Σw), B * u)
    MHE.correct!(p, P, C, inv(Σv), z)

    # Data copy
    xs[k+1, :] .= x
    xKFs[k+1, :] .= xKF
    xIFs[k+1, :] .= xIF
    xMHEs[k+1, :] .= P \ p
end

## Visualization
plt = plot(layout=(5, 1))

plot!(plt, xs[:, 1:2], labels=["x1" "x2"], subplot=1)
plot!(plt, xKFs[:, 1:2], labels=["xKF1" "xKF2"], subplot=1)
plot!(plt, xIFs[:, 1:2], labels=["xIF1" "xIF2"], subplot=1)
plot!(plt, xMHEs[:, 1:2], labels=["xMHE1" "xMHE2"], subplot=1)

for i in 1:4
    plot!(plt, ylabel="e$i", subplot=i+1)
    plot!(plt, (xKFs-xs)[:, i], label="KF", subplot=i + 1)
    plot!(plt, (xIFs-xs)[:, i], label="IF", subplot=i + 1)
    plot!(plt, (xMHEs-xs)[:, i], labels="MHE", subplot=i + 1)
end

display(plt)

