module JMHE

using Parameters

struct System{T}
    A::Matrix{T}
    G::Matrix{T}
    X::Matrix{T}

    C::Matrix{T}
    Y::Matrix{T}

    Q::Matrix{T}
    R::Matrix{T}
end

struct Workset{T}
    nθ::Int
    nx::Int

    s::Vector{T}
    p::Vector{T}

    S::Matrix{T}
    P::Matrix{T}
    M::Matrix{T}

    θ::Vector{T}
    x::Vector{Vector{T}}

    gθ::Vector{Matrix{T}}
    gx::Vector{Matrix{T}}
    g::Vector{Vector{T}}

    function Workset{T}(nθ::Int, nx::Int, N::Int) where {T}
        s = zeros(T, nθ)
        p = zeros(T, nx)

        S = zeros(T, nθ, nθ)
        P = zeros(T, nx, nx)
        M = zeros(T, nx, nθ)

        θ = zeros(T, nθ)
        x = [zeros(T, nx) for _ in 1:N+1]

        gθ = [zeros(T, nx, nθ) for _ in 1:N]
        gx = [zeros(T, nx, nx) for _ in 1:N]
        g = [zeros(T, nx) for _ in 1:N]

        return new{T}(nθ, nx, s, p, S, P, M, θ, x, gθ, gx, g)
    end
end

function correct!(workset, system, z)
    @unpack s, p, S, P, M = workset
    @unpack C, Y, R = system

    s .= s + Y' * R * z
    p .= p + C' * R * z

    S .= S + Y' * R * Y
    M .= M + C' * R * Y
    P .= P + C' * R * C

    return nothing
end

function predict!(workset, system, c)
    @unpack s, p, S, P, M = workset
    @unpack A, G, X, Q = system

    invP = inv(P)
    invQ = inv(Q)

    # 1. step

    D = S - M' * invP * M
    E = -A * invP * A' - G * invQ * G'
    F = X - A * invP * M

    d = s - M' * invP * p
    e = c + A * invP * p

    # Gains

    invE = inv(E)

    gθ = invP * (A' * invE * F - M)
    gx = -invP * A' * invE
    g = invP * (p + A' * invE * e)

    # 2. step

    S .= D - F' * invE * F
    P .= -invE
    M .= invE * F

    s .= d + F' * invE * e
    p .= -invE * e

    return gθ, gx, g
end

function recover_estimate(workset)
    @unpack nθ, nx, S, P, M, s, p = workset

    try
        sol = [S M'; M P] \ vcat(s, p)
        return sol[1:nθ], sol[nθ+1:end]
    catch _
        return NaN * zeros(nθ), NaN * zeros(nx)
    end
end

function smoothen(workset::Workset, system::System, Ŝ::Matrix, P̂::Matrix, M̂::Matrix, x̂::Vector, θ̂::Vector, z::Vector, c::Vector)
    @assert(length(c) == length(z) - 1)

    N = length(z) - 1

    workset.S .= Ŝ
    workset.P .= P̂
    workset.M .= M̂

    workset.s .= Ŝ * θ̂ + M̂' * x̂
    workset.p .= M̂ * θ̂ + P̂ * x̂

    s2, p2 = copy(workset.s), copy(workset.p)
    S2, P2, M2 = copy(workset.S), copy(workset.P), copy(workset.M)

    correct!(workset, system, z[1])

    @unpack gθ, gx, g = workset

    for k in 1:N
        gθ[k], gx[k], g[k] = predict!(workset, system, c[k])
        if k == 1
            s2 .= workset.s
            p2 .= workset.p
            S2 .= workset.S
            P2 .= workset.P
            M2 .= workset.M
        end
        correct!(workset, system, z[k+1])
    end

    # Backward pass
    @unpack θ, x = workset
    rθ, rx = recover_estimate(workset)
    θ .= rθ
    x[N+1] .= rx

    for k in N:-1:1
        x[k] .= g[k] + gx[k] * x[k+1] + gθ[k] * θ
    end

    return s2, p2, S2, P2, M2
end

end

