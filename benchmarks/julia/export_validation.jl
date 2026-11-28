using LinearAlgebra

include("operations.jl")

BLAS.set_num_threads(1)

output_dir = "results/cross_language/validation"

mkpath(output_dir)

for dtype in ("float32", "float64")

    T = dtype == "float32" ? Float32 : Float64

    for size in (32, 128, 256)

        a, b, bias = create_inputs(size, T)

        for (name, operation) in build_operations(a, b, bias)

            result = operation()

            filename = joinpath(
                output_dir,
                "$(name)_$(size)_$(dtype).bin"
            )

            open(filename, "w") do file

                if result isa Number
                    write(file, T(result))
                else
                    write(file, vec(result))
                end
            end

            println("Exported: ", filename)
        end
    end
end

println("PASS: Julia validation export")
