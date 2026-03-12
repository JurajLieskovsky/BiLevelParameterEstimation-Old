module IF

function predict!(x, P, A, G, Q, c)
    x .= A * x + c
    P .= inv(A * inv(P) * A' + G * inv(Q) * G')
    return nothing
end

function correct!(x, P, C, R, z)
    x .= P * x + C' * R * z
    P .= P + C' * R * C
    x .= inv(P) * x
    return nothing
end

end
