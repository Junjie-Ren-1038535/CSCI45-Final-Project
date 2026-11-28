
using LinearAlgebra
using Statistics


function create_inputs(n::Int, T::Type)

    indices = collect(0:(n*n-1))

    a = reshape(
        T.(
            ((indices .* 17 .+ 13) .% 257 .- 128)
            ./ 128.0
        ),
        n, n
    )

    b = reshape(
        T.(
            ((indices .* 29 .+ 7) .% 251 .- 125)
            ./ 125.0
        ),
        n, n
    )

    bias = T.(
        ((collect(0:(n-1)) .* 11) .% 31 .- 15)
        ./ 15.0
    )

    return a, b, bias
end


function matrix_multiply(a, b)
    return a * b
end


function matrix_add(a, b)
    return a + b
end


function relu(a)
    return max.(a, zero(eltype(a)))
end


function softmax(a)

    shifted = a .- maximum(a; dims=2)

    exponentials = exp.(shifted)

    return exponentials ./ sum(
        exponentials;
        dims=2
    )
end


function linear_forward(a, b, bias)

    return a * b .+ reshape(bias, 1, :)
end


function mean_squared_error(a, b)

    return mean((a .- b).^2)
end


function build_operations(a, b, bias)

    return [
        ("matmul", () -> matrix_multiply(a, b)),
        ("addition", () -> matrix_add(a, b)),
        ("relu", () -> relu(a)),
        ("softmax", () -> softmax(a)),
        ("linear", () -> linear_forward(a, b, bias)),
        ("mse", () -> mean_squared_error(a, b)),
    ]
end
