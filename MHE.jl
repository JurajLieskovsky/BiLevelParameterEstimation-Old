module MHE

using Parameters

struct System{T}
    A::Matrix{T}
    G::Matrix{T}
    C::Matrix{T}

    Q::Matrix{T}
    R::Matrix{T}
end

struct Workset{T}
    p::Vector{T}
    P::Matrix{T}

    p0::Vector{T}
    P0::Matrix{T}

    l::Vector{Vector{T}}
    L::Vector{Matrix{T}}
    x::Vector{Vector{T}}

    function Workset{T}(nx::Int, M::Int) where {T}
        p = zeros(T, nx)
        P = zeros(T, nx, nx)

        p0 = zeros(T, nx)
        P0 = zeros(T, nx, nx)

        l = [zeros(T, nx) for _ in 1:M]
        L = [zeros(T, nx, nx) for _ in 1:M]
        x = [zeros(T, nx) for _ in 1:M+1]

        return new{T}(p, P, p0, P0, l, L, x)
    end
end

function predict!(p, P, l, L, A, G, Q, c)
    e = copy(p)
    invE = inv(P)

    P .= inv(A * invE * A' + G * inv(Q) * G')
    p .= P * (c + A * invE * p)

    l .= invE * (e - A' * p)
    L .= invE * A' * P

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

    @unpack p, P, p0, P0, l, L, x = workset
    @unpack A, G, C, R, Q = system

    p .= p0
    P .= P0

    correct!(p, P, C, R, z[1])

    for k in 1:N
        predict!(p, P, l[k], L[k], A, G, Q, c[k])
        if advance && (k == 1)
            p0 .= p
            P0 .= P
        end
        MHE.correct!(p, P, C, R, z[k+1])
    end

    x[N+1] .= P \ p

    for k in N:-1:1
        x[k] .= l[k] + L[k] * x[k+1]
    end

    return nothing
end

end
