module VibrationSetup

using Parameters
using LinearAlgebra

struct System
    m1
    m2
    k1
    k2
    c1
    c2
end

function mass_matrix(parameters)
    @unpack m1, m2 = parameters
    return [
        m1 0.0
        0.0 m2
    ]
end

function stiffness_matrix(parameters)
    @unpack k1, k2 = parameters
    return [
        k1+k1 -k2
        -k2 k2
    ]
end

function damping_matrix(parameters)
    @unpack c1, c2 = parameters
    return [
        c1+c1 -c2
        -c2 c2
    ]
end

const actuation_matrix = [
    1.0 -1.0
    0.0 1.0
]

function f(parameters, x1, x0, u0, h=1e-2)
    q0, v0 = x0[1:2], x0[3:4]
    q1, v1 = x1[1:2], x1[3:4]

    M = mass_matrix(parameters)
    K = stiffness_matrix(parameters)
    C = damping_matrix(parameters)
    D = actuation_matrix

    return vcat(
        -q1 + q0 + h * v1,
        -M * v1 + M * v0 + h * (-K * q0 - C * v0 + D * u0)
    )
end

A(p, h) = [
    I(2) zeros(2, 2)
    -h*stiffness_matrix(p) mass_matrix(p)-h*damping_matrix(p)]

E(p, h) = [
    I(2) -h*I(2)
    zeros(2, 2) mass_matrix(p)
]

B(h) = [
    zeros(2, 2)
    h * actuation_matrix
]

end
