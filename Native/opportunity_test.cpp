#include "opportunity.hpp"
#include "test_helpers.hpp"
using namespace sb;
using test::rejects;
int main() try {
    rejects([] { Opportunity bad(0); }, "empty curriculum");
    vector<vector<int>> plain{{0, 1}, {0, 0}}, shortRow{{0}, {1, 0}};
    rejects([&] { SingleChange<vector<int>>(array{2, 2}, plain, shortRow, 0, 0, 0, 1); },
            "short row in a dynamic sequence");
    Opportunity allocator(5);
    const auto initial = allocator.weights();
    for (double p : initial)
        test::closeEnough(p, .2, "unequal starting probability");
    for (int i = 0; i < 50; ++i) {
        allocator.observe(0, true, i % 2);
        allocator.observe(1, true, false);
        allocator.observe(2, false, false);
    }
    const auto p = allocator.weights(.25);
    require(p[0] > p[3] && p[3] > p[1] && p[1] == p[2], "ineffective allocation");
    require(*std::min_element(p.begin(), p.end()) >= .05, "lost exploration");
    test::closeEnough(std::accumulate(p.begin(), p.end(), 0.), 1, "sampling mass");
    allocator.age(0);
    require(allocator.weights() == initial, "cannot refresh priorities");
    rejects([&] { allocator.age(1.2); }, "increasing confidence without observations");
    rejects([&] { allocator.observe(1, false, true); }, "invented effect");
    rejects([&] { allocator.observe(5, true, true); }, "nonexistent bucket");
    rejects([&] { allocator.weights(0); }, "disabled exploration");
    using Command = array<unsigned, 3>;
    using Changed = SingleChange<Command>;
    const array<int, 3> layout{2, 4, 3};
    array<Command, 2> a{{{0, 2, 1}, {1, 3, 0}}}, b = a;
    auto attempt = [&] { return Changed(layout, a, b, 1, 1, 0, 1); };
    rejects(attempt, "inert fork");
    b.back()[1] = 0;
    auto pair = attempt();
    require(pair.sign == -1 && pair.first == 5 && pair.second == 2, "incorrect challenger or arm");
    require(Changed(layout, a, b, 1, 0, 0, 1).sign == 1 && Changed(layout, a, b, 1, 1, 1, 1).sign == 0,
            "wrong winner credit");
    b[0][1] = 1;
    rejects(attempt, "mismatched prefix");
    b[0] = a[0];
    b[1][0] = 0;
    rejects(attempt, "multiple interventions");
    b[1][0] = 1;
    b[1][1] = 4;
    rejects(attempt, "bad alternative");
    std::cout << "Sampling, matched action validation and credit passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
