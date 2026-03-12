module MHE

function predict!(p, P, A, G, Q, c)
    e = copy(p)
    invE = inv(P)

    P .= inv(A * invE * A' + G * inv(Q) * G')
    p .= P * (c + A * invE * p)

    l = invE * (e - A' * p)
    L = invE * A' * P

    return l, L
end

function correct!(p, P, C, R, z)
    P .= P + C' * R * C
    p .= p + C' * R * z
    return nothing
end

end
