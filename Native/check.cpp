#include <package.hpp>
using namespace sb;
int main() {
    for (const auto &e : fs::directory_iterator("models/study-1-trajectory")) {
        if (e.path().extension() != ".safetensors")
            continue;
        Network n(e.path());
        std::cout << e.path() << " " << n.id << ' ' << n.layers.size() << ' ' << n.middle.size() << '\n';
        if (e.path().stem() == "evaluate") {
            require(n.saveEvaluator("native/copy.tmp") == n.id && read(e.path()) == read("native/copy.tmp"),
                    "round trip failed");
            fs::remove("native/copy.tmp");
        }
    }
}
