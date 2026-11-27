
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <faiss/IndexACORN.h>

// =====================================================
// Binary input utilities
// =====================================================

template <typename T>
std::vector<T> read_binary(
    const std::string& path,
    size_t count
) {
    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!file) {
        throw std::runtime_error(
            "Cannot open input file: " + path
        );
    }

    if (count >
        static_cast<size_t>(
            std::numeric_limits<std::streamsize>::max()
        ) / sizeof(T)) {
        throw std::runtime_error("Input size overflow");
    }

    const auto expected_bytes =
        static_cast<std::streamsize>(
            count * sizeof(T)
        );

    if (file.tellg() != expected_bytes) {
        throw std::runtime_error(
            "Unexpected file size: " + path
        );
    }

    file.seekg(0, std::ios::beg);

    std::vector<T> data(count);

    if (!file.read(
            reinterpret_cast<char*>(data.data()),
            expected_bytes
        )) {
        throw std::runtime_error(
            "Failed to read file: " + path
        );
    }

    return data;
}

// =====================================================
// Argument parsing
// =====================================================

int parse_int(
    const char* value,
    const std::string& name,
    int minimum
) {
    std::string text(value);
    size_t consumed = 0;

    int result = std::stoi(text, &consumed);

    if (consumed != text.size() ||
        result < minimum) {
        throw std::runtime_error(
            "Invalid argument: " + name
        );
    }

    return result;
}

// =====================================================
// Result validation
// =====================================================

int validate_results(
    const std::vector<faiss::idx_t>& ids,
    const std::vector<float>& distances,
    const char* mask,
    int N
) {
    std::set<faiss::idx_t> seen;

    int count = 0;
    bool encountered_missing = false;

    float previous_distance = -1.0f;

    for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];

        // FAISS uses -1 for missing results.
        if (id == -1) {
            encountered_missing = true;
            continue;
        }

        if (encountered_missing) {
            throw std::runtime_error(
                "Valid ID after missing result"
            );
        }

        if (id < 0 || id >= N) {
            throw std::runtime_error(
                "Returned ID outside database"
            );
        }

        if (mask[id] != 1) {
            throw std::runtime_error(
                "Returned ineligible vector ID: " +
                std::to_string(id)
            );
        }

        if (!seen.insert(id).second) {
            throw std::runtime_error(
                "Duplicate returned ID"
            );
        }

        const float distance = distances[i];

        if (!std::isfinite(distance) ||
            distance < 0.0f) {
            throw std::runtime_error(
                "Invalid squared L2 distance"
            );
        }

        if (distance < previous_distance) {
            throw std::runtime_error(
                "Distances not sorted"
            );
        }

        previous_distance = distance;
        ++count;
    }

    return count;
}

// =====================================================
// Main benchmark
// =====================================================

int main(int argc, char** argv) {
    try {
        static_assert(
            sizeof(float) == 4,
            "Expected 32-bit float"
        );

        static_assert(
            sizeof(int) == 4,
            "Expected 32-bit int"
        );

        if (argc != 16) {
            std::cerr
                << "Usage: acorn_benchmark "
                << "vectors metadata queries masks output "
                << "N d Q k M gamma M_beta ef_search "
                << "warmup_queries repetitions\n";

            return 1;
        }

        // -------------------------------------------------
        // 1. Parse configuration
        // -------------------------------------------------

        const std::string vectors_path = argv[1];
        const std::string metadata_path = argv[2];
        const std::string queries_path = argv[3];
        const std::string masks_path = argv[4];
        const std::string output_path = argv[5];

        const int N = parse_int(argv[6], "N", 1);
        const int d = parse_int(argv[7], "d", 1);
        const int Q = parse_int(argv[8], "Q", 1);
        const int k = parse_int(argv[9], "k", 1);

        const int M = parse_int(argv[10], "M", 2);
        const int gamma =
            parse_int(argv[11], "gamma", 1);
        const int M_beta =
            parse_int(argv[12], "M_beta", 1);

        const int ef_search =
            parse_int(argv[13], "ef_search", 1);

        const int warmup_queries =
            parse_int(argv[14], "warmup_queries", 0);

        const int repetitions =
            parse_int(argv[15], "repetitions", 1);

        if (k > N) {
            throw std::runtime_error("k exceeds N");
        }

        if (ef_search < k) {
            throw std::runtime_error(
                "ef_search must be at least k"
            );
        }

        const int64_t expanded_M =
            static_cast<int64_t>(M) * gamma;

        if (expanded_M >
            std::numeric_limits<int>::max() / 2) {
            throw std::runtime_error(
                "Graph parameter overflow"
            );
        }

        if (M_beta > 2 * expanded_M) {
            throw std::runtime_error(
                "M_beta exceeds 2 * M * gamma"
            );
        }

        // -------------------------------------------------
        // 2. Configure threading
        // -------------------------------------------------

        omp_set_dynamic(0);
        omp_set_num_threads(1);

        // -------------------------------------------------
        // 3. Load input data
        // -------------------------------------------------

        auto vectors = read_binary<float>(
            vectors_path,
            static_cast<size_t>(N) * d
        );

        auto metadata = read_binary<int>(
            metadata_path,
            N
        );

        auto queries = read_binary<float>(
            queries_path,
            static_cast<size_t>(Q) * d
        );

        auto masks = read_binary<char>(
            masks_path,
            static_cast<size_t>(Q) * N
        );

        for (float value : vectors) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "Nonfinite database vector"
                );
            }
        }

        for (float value : queries) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "Nonfinite query vector"
                );
            }
        }

        for (char value : masks) {
            if (value != 0 && value != 1) {
                throw std::runtime_error(
                    "Filter mask must contain 0 or 1"
                );
            }
        }

        std::cout << "Inputs loaded successfully.\n";
        std::cout << "Database size: " << N << "\n";
        std::cout << "Dimension: " << d << "\n";
        std::cout << "Query/filter cases: " << Q << "\n";
        std::cout << "OpenMP threads: "
                  << omp_get_max_threads() << "\n";

        // -------------------------------------------------
        // 4. Construct the ACORN index
        // -------------------------------------------------

        faiss::IndexACORNFlat index(
            d,
            M,
            gamma,
            metadata,
            M_beta,
            faiss::METRIC_L2
        );

        index.acorn.efSearch = ef_search;

        using Clock = std::chrono::steady_clock;

        const auto build_start = Clock::now();

        index.add(N, vectors.data());

        const auto build_end = Clock::now();

        const double build_ms =
            std::chrono::duration<double, std::milli>(
                build_end - build_start
            ).count();

        if (index.ntotal != N) {
            throw std::runtime_error(
                "Index size does not match database"
            );
        }

        std::cout << "Index construction complete.\n";
        std::cout << "Index add time (ms): "
                  << build_ms << "\n";

        // -------------------------------------------------
        // 5. Allocate reusable result buffers
        // -------------------------------------------------

        std::vector<faiss::idx_t> ids(k, -1);
        std::vector<float> distances(k);

        // -------------------------------------------------
        // 6. Warmup searches
        // -------------------------------------------------

        for (int w = 0; w < warmup_queries; ++w) {
            const int q = w % Q;

            char* mask =
                masks.data() +
                static_cast<size_t>(q) * N;

            index.search(
                1,
                queries.data() +
                    static_cast<size_t>(q) * d,
                k,
                distances.data(),
                ids.data(),
                mask
            );

            validate_results(
                ids, distances, mask, N
            );
        }

        std::cout << "Warmup complete.\n";

        // -------------------------------------------------
        // 7. Prepare output
        // -------------------------------------------------

        std::ofstream output(output_path);

        if (!output) {
            throw std::runtime_error(
                "Cannot open output file"
            );
        }

        output << std::setprecision(17);

        output
            << "case_id,repetition,latency_ms,num_results";

        for (int i = 0; i < k; ++i) {
            output << ",id_" << i;
        }

        for (int i = 0; i < k; ++i) {
            output << ",distance_" << i;
        }

        output << "\n";

        int64_t total_searches = 0;

        // -------------------------------------------------
        // 8. Execute measured searches
        // -------------------------------------------------

        for (int r = 0; r < repetitions; ++r) {
            for (int q = 0; q < Q; ++q) {
                const float* query =
                    queries.data() +
                    static_cast<size_t>(q) * d;

                char* mask =
                    masks.data() +
                    static_cast<size_t>(q) * N;

                // Only the native search is timed.
                const auto start = Clock::now();

                index.search(
                    1,
                    query,
                    k,
                    distances.data(),
                    ids.data(),
                    mask
                );

                const auto end = Clock::now();

                const double latency_ms =
                    std::chrono::duration<
                        double, std::milli
                    >(end - start).count();

                // Validation occurs outside the timer.
                const int num_results =
                    validate_results(
                        ids, distances, mask, N
                    );

                // CSV writing also occurs outside the timer.
                output
                    << q << ","
                    << r << ","
                    << latency_ms << ","
                    << num_results;

                for (auto id : ids) {
                    output << "," << id;
                }

                for (int i = 0; i < k; ++i) {
                    if (ids[i] == -1) {
                        output << ",nan";
                    } else {
                        output << "," << distances[i];
                    }
                }

                output << "\n";

                ++total_searches;
            }
        }

        output.close();

        if (!output) {
            throw std::runtime_error(
                "Failed to write complete output"
            );
        }

        std::cout << "Benchmark complete.\n";
        std::cout << "Measured searches: "
                  << total_searches << "\n";
        std::cout << "Results written to: "
                  << output_path << "\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "ERROR: "
                  << error.what() << "\n";

        return 1;
    }
}
