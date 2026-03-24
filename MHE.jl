module MHE

using Parameters

struct System{T}
    A::Matrix{T}
    G::Matrix{T}
    C::Matrix{T}

    Q::Matrix{T}
    R::Matrix{T}
end

struct BackSubstitution{T}
    bias::Vector{T}
    gain::Matrix{T}

    function BackSubstitution{T}(n::Int, m::Int) where {T}
        bias = zeros(T, n)
        gain = zeros(T, n, m)
        return new{T}(bias, gain)
    end
end

struct Workset{T}
    p::Vector{T}
    P::Matrix{T}

    p0::Vector{T}
    P0::Matrix{T}

    x::Vector{Vector{T}}
    w::Vector{Vector{T}}
    v::Vector{Vector{T}}

    bck_x::Vector{BackSubstitution{T}}
    bck_w::Vector{BackSubstitution{T}}

    function Workset{T}(nx::Int, nw::Int, nv::Int, M::Int) where {T}
        p = zeros(T, nx)
        P = zeros(T, nx, nx)

        p0 = zeros(T, nx)
        P0 = zeros(T, nx, nx)

        x = [zeros(T, nx) for _ in 1:M+1]
        w = [zeros(T, nw) for _ in 1:M]
        v = [zeros(T, nv) for _ in 1:M+1]

        bck_x = [BackSubstitution{T}(nx, nx) for _ in 1:M]
        bck_w = [BackSubstitution{T}(nw, nx) for _ in 1:M]

        return new{T}(p, P, p0, P0, x, w, v, bck_x, bck_w)
    end
end

function predict!(p, P, bck_x, bck_w, A, G, Q, c)
    invP = inv(P)
    invQ = inv(Q)

    E = -A * invP * A' - G * invQ * G'
    e = c + A * invP * p

    invE = inv(E)

    bck_x.gain .= -invP * A' * invE
    bck_x.bias .= invP * (p + A' * invE * e)

    bck_w.gain .= -invQ * G' * invE
    bck_w.bias .= invQ * G' * invE * e

    P .= -invE
    p .= -invE * e

    return nothing
end

function correct!(p, P, C, R, z)
    P .= P + C' * R * C
    p .= p + C' * R * z
    return nothing
end

function set_initial_conditions(workset, P̂::Matrix, x̂::Vector)
    workset.P0 .= P̂
    workset.p0 .= P̂ * x̂
end

function smoothen(workset::Workset, system::System, z::Vector, c::Vector, advance=false)
    @assert(length(c) == length(z) - 1)

    N = length(z) - 1

    @unpack p, P, p0, P0 = workset
    @unpack x, w, v = workset
    @unpack bck_x, bck_w = workset
    @unpack A, G, C, R, Q = system

    p .= p0
    P .= P0

    correct!(p, P, C, R, z[1])

    for k in 1:N
        predict!(p, P, bck_x[k], bck_w[k], A, G, Q, c[k])
        if advance && (k == 1)
            p0 .= p
            P0 .= P
        end
        MHE.correct!(p, P, C, R, z[k+1])
    end

    x[N+1] .= P \ p

    for k in N:-1:1
        x[k] .= bck_x[k].bias + bck_x[k].gain * x[k+1]
        w[k] .= bck_w[k].bias + bck_w[k].gain * x[k+1]
    end

    for k in 1:N+1
        v[k] .= z[k] - C * x[k]
    end

    return nothing
end

end
