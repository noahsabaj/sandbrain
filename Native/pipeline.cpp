#include <sys/wait.h>
#include <spawn.h>
#include <filesystem>
#include <cstdlib>
#include <vector>
#include <string>
#include <iostream>
#include <stdexcept>
extern char **environ;
using namespace std;
void run(vector<string> args) {
    vector<char *> v;
    for (auto &t : args)
        v.push_back(t.data());
    v.push_back(nullptr);
    pid_t pid;
    int status;
    if (posix_spawn(&pid, v[0], nullptr, nullptr, v.data(), environ) != 0)
        throw runtime_error(args.front());
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            throw runtime_error("waitpid");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw runtime_error(args.front() + " failed");
}
int main(int argc, char **argv) try {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    setenv("OPENBLAS_NUM_THREADS", "1", 1);
    string task = argc > 1 ? argv[1] : "encode";
    string workers = argc > 2 ? argv[2] : "4";
    if (task != "fit" && task != "encode" && task != "evaluate" && task != "package" && task != "summary" &&
        task != "check")
        throw runtime_error("unknown task " + task);
    filesystem::create_directories("native/cache");
    for (string n : {"1", "2"}) {
        string model = "models/mind-" + n;
        if (task == "encode")
            for (string source : vector<string>{"selection", "audit", "broad-" + n, "train-" + n,
                                                n == "1" ? "ending" : "ending-b", "end-test", "end-audit"}) {
                auto target = "native/cache/" + source + "-" + n;
                cerr << "encoding " << target << endl;
                run({"native/encode", model, "fitted/" + source + "/forks.bin", target, workers});
            }
        if (task == "fit")
            for (string s : {"broad", "standard", "finish"}) {
                string prefix = s == "standard" ? "train-" + n
                                : s == "broad"  ? "broad-" + n
                                : n == "1"      ? "ending"
                                                : "ending-b";
                string id = s + "-cpp-" + n;
                string selection = s == "finish" ? "end-test" : "selection",
                       audit = s == "finish" ? "end-audit" : "audit";
                run({"native/fit", "native/cache/" + prefix + "-" + n, "native/cache/" + selection + "-" + n,
                     "native/cache/" + audit + "-" + n, "models/study-" + n + "-trajectory", "models/" + id,
                     n == "1" ? "71451" : "39231", s});
            }
    }
    if (task == "fit" && filesystem::exists("native/open"))
        run({"native/open"});
    if (task == "evaluate" || task == "package" || task == "check" || task == "summary")
        run({"native/" + task});
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
