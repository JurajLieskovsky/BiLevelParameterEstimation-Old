using Revise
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
P0 = 1e-4 * Matrix{Float64}(I, 4, 4)
x0 = x + [1e-2, 1e-2 * pi, 0, 0]

PKF = copy(P0)
xKF = copy(x0)

PIF = inv(P0)
xIF = copy(x0)

P = inv(P0)
p = P * x0

## Initial correction
z = C * x + cholesky(Σv).L * randn(2)
KF.correct!(xKF, PKF, C, Σv, z)
IF.correct!(xIF, PIF, C, inv(Σv), z)
MHE.correct!(p, P, C, inv(Σv), z)

## Rollout
xs = [zeros(CartPoleODE.nx) for _ in 1:N+1]
us = [zeros(CartPoleODE.nu) for _ in 1:N]
zs = [zeros(2) for _ in 1:N+1]

xKFs = zeros(N + 1, CartPoleODE.nx)
xIFs = zeros(N + 1, CartPoleODE.nx)
xMHEs = zeros(N + 1, CartPoleODE.nx)
xCORs = zeros(N + 1, CartPoleODE.nx)

l = Vector{Vector{Float64}}(undef, N)
L = Vector{Matrix{Float64}}(undef, N)

zs[1] .= z
xs[1] .= x

xKFs[1, :] .= xKF
xIFs[1, :] .= xIF
xMHEs[1, :] .= P \ p

for k in 1:N
    # System step
    u = [1e-2]
    x .= A * x + B * u + G * cholesky(Σw).L * randn(2)
    z .= C * x + cholesky(Σv).L * randn(2)

    # KF step
    KF.predict!(xKF, PKF, A, G, Σw, B * u)
    KF.correct!(xKF, PKF, C, Σv, z)

    # IF step
    IF.predict!(xIF, PIF, A, G, inv(Σw), B * u)
    IF.correct!(xIF, PIF, C, inv(Σv), z)

    # MHE step
    l[k], L[k] = MHE.predict!(p, P, A, G, inv(Σw), B * u)
    MHE.correct!(p, P, C, inv(Σv), z)

    # Data copy
    xs[k+1] .= x
    us[k] .= u
    zs[k+1] .= z

    xKFs[k+1, :] .= xKF
    xIFs[k+1, :] .= xIF
    xMHEs[k+1, :] .= P \ p
end

## Smoothing
xCORs[N+1, :] = xMHEs[N+1, :]

for k in N:-1:1
    xCORs[k, :] .= l[k] + L[k] * xCORs[k+1, :]
end

## Smoother
system = MHE.System{Float64}(A, G, C, inv(Σw), inv(Σv))
workset = MHE.Workset{Float64}(CartPoleODE.nx, N)

MHE.smoothen(workset, system, inv(P0), x0, zs, map(u_k -> B * u_k, us))

## Visualization
plt = plot(layout=(4, 1))

for i in 1:4
    xi = map(x_k -> x_k[i], xs)
    plot!(plt, ylabel="e$i", subplot=i)
    plot!(plt, xKFs[:, i] - xi, label="KF", subplot=i)
    plot!(plt, xIFs[:, i] - xi, label="IF", subplot=i)
    plot!(plt, xMHEs[:, i] - xi, labels="MHE", subplot=i)
    plot!(plt, xCORs[:, i] - xi, labels="COR", subplot=i)
    plot!(plt, map(x_k -> x_k[i], workset.x) - xi, labels="SMTH", subplot=i)
end

display(plt)

