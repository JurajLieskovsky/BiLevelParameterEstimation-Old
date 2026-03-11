module KF

function predict!(x, P, A, G, Q, c)
    x .= A * x + c
    P .= A * P * A' + G * Q * G'

    return nothing
end

function correct!(x, P, C, R, z)
    S = C * P * C' + R
    L = P * C' * inv(S)

    x .= x - L * (C * x - z)
    P .= P - L * S * L'

    return nothing
end

end
