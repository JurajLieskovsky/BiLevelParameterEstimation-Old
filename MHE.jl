module MHE

function predict!(p, P, A, G, Q, c)
    inv_pre = inv(P)
    P .= inv(A * inv_pre * A' + G * inv(Q) * G')
    p .= P * (c + A * inv_pre * p)
    return nothing
end

function correct!(p, P, C, R, z)
    P .= P + C' * R * C
    p .= p + C' * R * z
    return nothing
end

end
