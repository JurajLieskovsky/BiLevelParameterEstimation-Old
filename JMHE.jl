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

struct Distribution{T}
    S::Matrix{T}
    P::Matrix{T}
    M::Matrix{T}

    s::Vector{T}
    p::Vector{T}

    function Distribution{T}(nθ, nx) where {T}
        S = zeros(T, nθ, nθ)
        P = zeros(T, nx, nx)
        M = zeros(T, nx, nθ)

        s = zeros(T, nθ)
        p = zeros(T, nx)

        return new{T}(S, P, M, s, p)
    end
end

function copy!(destination::Distribution, source::Distribution)
    destination.S .= source.S
    destination.P .= source.P
    destination.M .= source.M

    destination.s .= source.s
    destination.p .= source.p

    return nothing
end

struct SweepTerms{T}
    l::Vector{T}
    lθ::Matrix{T}
    lx::Matrix{T}

    function SweepTerms{T}(n::Int, nθ::Int, nx::Int) where {T}
        l = zeros(T, n)
        lθ = zeros(T, n, nθ)
        lx = zeros(T, n, nx)

        return new{T}(l, lθ, lx)
    end
end

struct Workset{T}
    nθ::Int
    nx::Int
    nw::Int

    H::Distribution{T}
    H0::Distribution{T}

    θ::Vector{T}
    x::Vector{Vector{T}}
    w::Vector{Vector{T}}

    β::Vector{SweepTerms{T}}
    γ::Vector{SweepTerms{T}}

    function Workset{T}(nθ::Int, nx::Int, nw, N::Int) where {T}
        H = Distribution{T}(nθ, nx)
        H0 = Distribution{T}(nθ, nx)

        θ = zeros(T, nθ)
        x = [zeros(T, nx) for _ in 1:N+1]
        w = [zeros(T, nw) for _ in 1:N]

        β = [SweepTerms{T}(nx, nθ, nx) for _ in 1:N]
        γ = [SweepTerms{T}(nθ, nθ, nx) for _ in 1:N]

        return new{T}(nθ, nx, nw, H, H0, θ, x, w, β, γ)
    end
end

function correct!(workset, system, z)
    @unpack s, p, S, P, M = workset.H
    @unpack C, Y, R = system

    s .= s + Y' * R * z
    p .= p + C' * R * z

    S .= S + Y' * R * Y
    M .= M + C' * R * Y
    P .= P + C' * R * C

    return nothing
end

function predict!(workset, β, γ, system, c)
    @unpack s, p, S, P, M = workset.H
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

    β.lθ .= invP * (A' * invE * F - M)
    β.lx .= -invP * A' * invE
    β.l .= invP * (p + A' * invE * e)

    γ.lθ .= invQ * G' * invE * F
    γ.lx .= -invQ * G' * invE
    γ.l .= invQ * G' * invE * e

    # 2. step

    S .= D - F' * invE * F
    P .= -invE
    M .= invE * F

    s .= d + F' * invE * e
    p .= -invE * e

    return nothing
end

function set_initial_conditions(workset, Ŝ::Matrix, P̂::Matrix, M̂::Matrix, x̂::Vector, θ̂::Vector)
    @unpack s, p, S, P, M = workset.H0

    S .= Ŝ
    P .= P̂
    M .= M̂

    s .= Ŝ * θ̂ + M̂' * x̂
    p .= M̂ * θ̂ + P̂ * x̂

    return nothing
end

function recover_estimate(workset)
    @unpack nθ, nx = workset
    @unpack S, P, M, s, p = workset.H

    try
        sol = [S M'; M P] \ vcat(s, p)
        return sol[1:nθ], sol[nθ+1:end]
    catch _
        return NaN * zeros(nθ), NaN * zeros(nx)
    end
end

function smoothen(workset::Workset, system::System, z::Vector, c::Vector, advance=false)
    @assert(length(c) == length(z) - 1)

    N = length(z) - 1

    copy!(workset.H, workset.H0)
    correct!(workset, system, z[1])

    for k in 1:N
        predict!(workset, workset.β[k], workset.γ[k], system, c[k])
        if advance && (k == 1)
            copy!(workset.H0, workset.H)
        end
        correct!(workset, system, z[k+1])
    end

    # Backward pass
    @unpack θ, x, w = workset

    rθ, rx = recover_estimate(workset)
    θ .= rθ
    x[N+1] .= rx

    for k in N:-1:1
        x[k] .= workset.β[k].l + workset.β[k].lx * x[k+1] + workset.β[k].lθ * θ
        w[k] .= workset.γ[k].l + workset.γ[k].lx * x[k+1] + workset.γ[k].lθ * θ
    end

    return nothing
end

end

