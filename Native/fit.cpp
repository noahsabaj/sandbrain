#include "value_net.hpp"
using namespace sb;
int main(int argc, char **argv) try {
    require(argc == 8, "fit train selection audit template destination seed treatment");
    auto start = std::chrono::steady_clock::now();
    Archive train(argv[1]), select(argv[2]), audit(argv[3]);
    fs::path src = argv[4], dest = argv[5];
    auto cfg = parse(read(src / "deliberation.json"));
    for (auto d : {&train, &select, &audit})
        require(text(cfg.get(), "dynamics") == string(d->info.world, 12) &&
                    text(cfg.get(), "gate") == string(d->info.gate, 12),
                "different world model");
    require(train.info.seed != select.info.seed && select.info.seed != audit.info.seed &&
                train.info.seed != audit.info.seed,
            "overlap");
    const string treatment = argv[7];
    require(treatment == "finish" || treatment == "broad" || treatment == "standard", "unknown treatment");
    require(train.info.steps == select.info.steps && select.info.steps == audit.info.steps &&
                train.info.steps == (treatment == "finish" ? 256 : 32) && select.info.rows >= 2,
            "inconsistent target horizons or empty selection split");
    array<float, 5> weights = treatment == "finish"  ? array<float, 5>{0, 0, 0, 0, 1}
                              : treatment == "broad" ? array<float, 5>{0, .05f, .2f, .3f, .45f}
                                                     : array<float, 5>{.15f, .2f, .25f, .25f, .15f};
    Network original(src / "evaluate.safetensors");
    DecisionFit fit(original, std::stoul(argv[6]));
    double ss = 0;
    for (const auto &r : train.data) {
        float avg = 0, values[siblings]{};
        for (int b = 0; b < siblings; b++) {
            for (int i = 0; i < 5; i++)
                values[b] += weights[i] * r.label[b][i];
            avg += values[b] / siblings;
        }
        for (float v : values)
            ss += double(v - avg) * (v - avg);
    }
    fit.scale = std::sqrt(ss / train.data.size() / siblings);
    require(fit.scale > 1e-5, "flat targets");
    Network winner;
    int epoch = 0;
    double best = 1.e20;
    const int steps = 2400;
    for (int i = 1; i <= steps; i++) {
        fit.update(train, weights, .0017f * (1 - .9f * i / steps));
        if (i == 64 || i % 300 == 0) {
            auto val = fit.evaluate(select, weights, 0, 0, select.info.rows / 2);
            if (val.mse < best) {
                best = val.mse;
                winner = fit.net;
                epoch = i;
            }
        }
    }
    require(epoch > 0, "no checkpoint");
    fit.net = winner;
    // Lock the 90th percentile on separate calibration records before the final test.
    auto cal = fit.evaluate(select, weights, 0, select.info.rows / 2, select.info.rows);
    auto test = fit.evaluate(audit, weights, cal.cutoff, 0, audit.info.rows);
    fs::create_directories(dest);
    for (const auto &entry : fs::directory_iterator(src))
        if (entry.path().extension() == ".safetensors" && entry.path().stem() != "evaluate")
            fs::copy_file(entry.path(), dest / entry.path().filename(), fs::copy_options::overwrite_existing);
    string id = winner.saveEvaluator(dest / "evaluate.safetensors");
    require(Network(dest / "evaluate.safetensors").id == id, "invalid export");
    json_object_object_add(cfg.get(), "evaluate", json_object_new_string(id.c_str()));
    json_object_object_add(cfg.get(), "margin", json_object_new_double(cal.cutoff));
    write(dest / "deliberation.json", json_object_to_json_string_ext(cfg.get(), JSON_C_TO_STRING_PLAIN));
    std::ostringstream stat;
    stat << "model,training,positions,epoch,cutoff,overrides,mse,null,gain,lastGain,seconds\n"
         << dest.filename().string() << "," << train.info.rows << "," << audit.info.rows << "," << epoch
         << "," << cal.cutoff << "," << test.overrides << "," << test.mse << "," << test.blank << ","
         << test.gain << "," << test.last << ","
         << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "\n";
    write(dest / "training.csv", stat.str());
    std::cout << stat.str() << std::flush;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
