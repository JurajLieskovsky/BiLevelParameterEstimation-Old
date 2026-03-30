module UpperLevel

using JuMP
import Ipopt

struct OptimizationParameters
    θ
    P0
    Q
    R
    x̄
    w̄
    v̄
    dxdθ
    dwdθ
    dvdθ
    N
end

function initialize_optimization(nx, nw, nv, nθ, N)
    model = JuMP.Model(Ipopt.Optimizer)
    set_attribute(model, "print_level", 1)

    @variable(model, P0[1:nx,1:nx] in Parameter(0.0))
    @variable(model, Q[1:nw, 1:nw] in Parameter(0.0))
    @variable(model, R[1:nv, 1:nv] in Parameter(0.0))

    @variable(model, x̄[1:nx] in Parameter(0.0))
    @variable(model, w̄[1:nw, 1:N] in Parameter(0.0))
    @variable(model, v̄[1:nv, 1:N+1] in Parameter(0.0))

    @variable(model, dxdθ[1:nx, 1:nθ] in Parameter(0.0))
    @variable(model, dwdθ[1:nw, 1:nθ, 1:N] in Parameter(0.0))
    @variable(model, dvdθ[1:nv, 1:nθ, 1:N+1] in Parameter(0.0))

    @variable(model, θ[1:nθ])
    @constraint(model, θ[1:2] .>= 0.3)
    @constraint(model, θ[3:6] .>= 0)

    x0 = x̄ + dxdθ * θ
    w = [w̄[:, k] + dwdθ[:, :, k] * θ for k in 1:N]
    v = [v̄[:, k] + dvdθ[:, :, k] * θ for k in 1:N+1]

    @objective(model, Min, (x0 - x0)' * P0 * (x0 - x0) + sum(w[k]' * Q * w[k] for k in 1:N) + sum(v[k]' * R * v[k] for k in 1:N+1))

    parameters = OptimizationParameters(θ, P0, Q, R, x̄, w̄, v̄, dxdθ, dwdθ, dvdθ, N)

    return model, parameters
end

function update_optimization!(parameters, pre_workset, sensitivity_workset, P0, Q, R)
    set_parameter_value.(parameters.P0, P0)
    set_parameter_value.(parameters.Q, Q)
    set_parameter_value.(parameters.R, R)

    set_parameter_value.(parameters.x̄, pre_workset.x[1])
    set_parameter_value.(parameters.dxdθ, sensitivity_workset.x[1])

    for k in 1:parameters.N
        set_parameter_value.(parameters.w̄[:, k], pre_workset.w[k])
        set_parameter_value.(parameters.dwdθ[:, :, k], sensitivity_workset.w[k])
    end

    for k in 1:parameters.N+1
        set_parameter_value.(parameters.v̄[:, k], pre_workset.v[k])
        set_parameter_value.(parameters.dvdθ[:, :, k], sensitivity_workset.v[k])
    end
end

end
