#include "trajectory.hpp"
using namespace sb;
using Clock = std::chrono::steady_clock;
struct Reader {
    std::ifstream stream;
    template <class T> T scalar() {
        T x;
        bytes(&x, sizeof(x));
        return x;
    }
    void bytes(void *ptr, int n) {
        stream.read(static_cast<char *>(ptr), n);
        if (!stream)
            throw std::runtime_error("bad archive");
    }
};
int main(int argc, char **argv) try {
    require(argc >= 5, "encode model archive destination workers [max]");
    Model model(argv[1]);
    fs::path source(argv[2]), file(argv[3]);
    int jobs = std::clamp(std::stoi(argv[4]), 1, 12);
    Reader input{std::ifstream(source, std::ios::binary)};
    auto integer = [&]() { return input.scalar<int32_t>(); };
    CacheInfo info;
    require(integer() == 20261227, "version");
    info.seed = integer();
    info.rows = integer();
    require(integer() == 8 && integer() == 159 && integer() == 128 && integer() == 13 && integer() == 5,
            "archive layout");
    require(integer() == 1 && integer() == 3 && integer() == 6 && integer() == 12, "archive horizons");
    info.steps = integer();
    require(input.scalar<uint8_t>() == 12, "identifier");
    char id[12];
    input.bytes(id, 12);
    require(model.actor.id == string(id, 12) && info.steps > 12, "unexpected parent");
    require(fs::file_size(source) == uint64_t(input.stream.tellg()) + 838ULL * info.rows, "truncated");
    if (argc > 5)
        info.rows = std::min(info.rows, (uint32_t)std::stoul(argv[5]));
    std::copy_n(model.dynamics.id.data(), 12, info.world);
    std::copy_n(model.gate.id.data(), 12, info.gate);
    require(info.rows > 0, "empty archive");
    const int span = 128;
    size_t num = (size_t(info.rows) + span - 1) / span;
    std::ofstream output(file.string() + ".part", std::ios::binary);
    output.write((const char *)&info, sizeof(info));
    require(output.good(), "cannot open output");
    std::atomic<size_t> next{0}, written{0};
    std::mutex io;
    std::exception_ptr error;
    auto start = Clock::now();
    auto process = [&]() {
        Rollouts engine(model);
        vector<Start> rows(span);
        vector<Encoded> out(span);
        for (;;) {
            size_t part = next.fetch_add(1);
            if (part >= num)
                break;
            size_t at = part * span, n = std::min<size_t>(span, info.rows - at);
            {
                std::lock_guard lock(io);
                input.stream.seekg(65 + 838ULL * at);
                for (size_t i = 0; i < n; i++) {
                    input.bytes(rows[i].seen.data(), 574);
                    for (int j = 0; j < 8; j++) {
                        input.bytes(rows[i].cmd[j].data(), 13);
                        input.bytes(rows[i].label[j], 20);
                    }
                }
            }
            engine.encode(rows.data(), out.data(), (int)n, info.seed ^ uint32_t(part * 7014389u + 99u));
            {
                std::lock_guard lock(io);
                output.seekp(sizeof(info) + sizeof(Encoded) * at);
                output.write((const char *)out.data(), n * sizeof(Encoded));
                if (!output.good())
                    throw std::runtime_error("disk write error");
                if (++written % 256 == 0 || written == num)
                    std::cout << written << "/" << num << " blocks "
                              << std::chrono::duration<double>(Clock::now() - start).count() << "s"
                              << std::endl;
            }
        }
    };
    auto run = [&]() {
        try {
            process();
        } catch (...) {
            next.store(num);
            std::lock_guard lock(io);
            if (!error)
                error = std::current_exception();
        }
    };
    vector<std::thread> pool;
    try {
        for (int j = 1; j < jobs; j++)
            pool.emplace_back(run);
    } catch (...) {
        next.store(num);
        for (auto &t : pool)
            t.join();
        throw;
    }
    run();
    for (auto &t : pool)
        t.join();
    output.close();
    if (error) {
        fs::remove(file.string() + ".part");
        std::rethrow_exception(error);
    }
    require(output.good() && written == num, "missing block");
    fs::rename(file.string() + ".part", file);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
