using LinearAlgebra
using ForwardDiff
using Plots

using CartPoleODE

include("KF.jl")
using .KF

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

x̂ = copy(x)
P = Matrix{Float64}(I, 4, 4)

## Rollout
xs = zeros(N + 1, CartPoleODE.nx)
x̂s = zeros(N + 1, CartPoleODE.nx)

xs[1, :] .= x
x̂s[1, :] .= x̂

for k in 1:N
    # System step
    u = zeros(CartPoleODE.nu)
    x .= A * x + B * u + G * cholesky(Σw).L * randn(2)
    z = C * x + cholesky(Σv).L * randn(2)

    # KF step
    KF.predict!(x̂, P, A, G, Σw, B * u)
    KF.correct!(x̂, P, C, Σv, z)

    # Data copy
    xs[k+1, :] .= x
    x̂s[k+1, :] .= x̂
end

plt = plot(xs[:, 1:2], labels=["x1" "x2"])
plot!(plt, x̂s[:, 1:2], labels=["x̂1" "x̂2"])

