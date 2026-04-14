module MHE

using Parameters

struct System{T}
    E::Matrix{T}
    A::Matrix{T}
    G::Matrix{T}
    C::Matrix{T}

    Q::Matrix{T}
    R::Matrix{T}
end

struct BackSubstitution{T}
    bias::Union{Vector{T},Matrix{T}}
    gain::Matrix{T}
end

function BackSubstitution{T}(n::Int, m::Int) where {T}
    bias = zeros(T, n)
    gain = zeros(T, n, m)
    return BackSubstitution{T}(bias, gain)
end

function BackSubstitution{T}(n::Int, m::Int, l::Int) where {T}
    bias = zeros(T, n, l)
    gain = zeros(T, n, m)
    return BackSubstitution{T}(bias, gain)
end

struct Workset{T}
    p::Union{Vector{T},Matrix{T}}
    P::Matrix{T}

    p0::Union{Vector{T},Matrix{T}}
    P0::Matrix{T}

    λ::Vector{Union{Vector{T},Matrix{T}}}
    x::Vector{Union{Vector{T},Matrix{T}}}
    w::Vector{Union{Vector{T},Matrix{T}}}
    v::Vector{Union{Vector{T},Matrix{T}}}

    bck_λ::Vector{BackSubstitution{T}}
    bck_x::Vector{BackSubstitution{T}}
    bck_w::Vector{BackSubstitution{T}}
end

function Workset{T}(nx::Int, nw::Int, nv::Int, M::Int) where {T}
    p = zeros(T, nx)
    P = zeros(T, nx, nx)

    p0 = zeros(T, nx)
    P0 = zeros(T, nx, nx)

    λ = [zeros(T, nx) for _ in 1:M+1]
    x = [zeros(T, nx) for _ in 1:M+1]
    w = [zeros(T, nw) for _ in 1:M]
    v = [zeros(T, nv) for _ in 1:M+1]

    bck_λ = [BackSubstitution{T}(nx, nx) for _ in 1:M]
    bck_x = [BackSubstitution{T}(nx, nx) for _ in 1:M]
    bck_w = [BackSubstitution{T}(nw, nx) for _ in 1:M]

    return Workset{T}(p, P, p0, P0, λ, x, w, v, bck_λ, bck_x, bck_w)
end

function Workset{T}(nx::Int, nw::Int, nv::Int, nθ::Int, M::Int) where {T}
    p = zeros(T, nx, nθ)
    P = zeros(T, nx, nx)

    p0 = zeros(T, nx, nθ)
    P0 = zeros(T, nx, nx)

    λ = [zeros(T, nx, nθ) for _ in 1:M+1]
    x = [zeros(T, nx, nθ) for _ in 1:M+1]
    w = [zeros(T, nw, nθ) for _ in 1:M]
    v = [zeros(T, nv, nθ) for _ in 1:M+1]

    bck_λ = [BackSubstitution{T}(nx, nx, nθ) for _ in 1:M]
    bck_x = [BackSubstitution{T}(nx, nx, nθ) for _ in 1:M]
    bck_w = [BackSubstitution{T}(nw, nx, nθ) for _ in 1:M]

    return Workset{T}(p, P, p0, P0, λ, x, w, v, bck_λ, bck_x, bck_w)
end

function predict!(p, P, bck_λ, bck_x, bck_w, E, A, G, Q, c)
    invP = inv(P)
    invQ = inv(Q)

    S = A * invP * A' + G * invQ * G'
    s = c + A * invP * p

    invS = inv(S)

    bck_λ.gain .= -invS * E
    bck_λ.bias .= invS * s

    bck_x.gain .= invP * A' * invS * E
    bck_x.bias .= invP * (p - A' * invS * s)

    bck_w.gain .= invQ * G' * invS * E
    bck_w.bias .= -invQ * G' * invS * s

    P .= E' * invS * E
    p .= E' * invS * s

    return nothing
end

function correct!(p, P, C, R, z)
    P .= P + C' * R * C
    p .= p + C' * R * z
    return nothing
end

function set_initial_conditions(workset, P̂::Matrix, x̂::Union{Vector,Matrix})
    workset.P0 .= P̂
    workset.p0 .= P̂ * x̂
end

function smoothen(workset::Workset, system::System, z::Vector, c::Vector, p_extra = nothing, advance=false)
    @assert(length(c) == length(z) - 1)

    N = length(z) - 1

    @unpack p, P, p0, P0 = workset
    @unpack λ, x, w, v = workset
    @unpack bck_λ, bck_x, bck_w = workset
    @unpack E, A, G, C, R, Q = system

    p .= p0
    P .= P0

    correct!(p, P, C, R, z[1])

    for k in 1:N
        if p_extra !== nothing && k != N
            p += p_extra[k]
        end

        predict!(p, P, bck_λ[k], bck_x[k], bck_w[k], E, A, G, Q, c[k])

        if advance && (k == 1)
            p0 .= p
            P0 .= P
        end

        MHE.correct!(p, P, C, R, z[k+1])
    end

    x[N+1] .= P \ p

    for k in N:-1:1
        λ[k] .= bck_λ[k].bias + bck_λ[k].gain * x[k+1]
        x[k] .= bck_x[k].bias + bck_x[k].gain * x[k+1]
        w[k] .= bck_w[k].bias + bck_w[k].gain * x[k+1]
    end

    for k in 1:N+1
        v[k] .= z[k] - C * x[k]
    end

    return nothing
end

end
