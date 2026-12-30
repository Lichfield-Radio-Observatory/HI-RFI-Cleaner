// check_vs_python.cpp V1.1_121226 - compare the C++ cleaner with reference results written by make_reference.py.
//   check_vs_python ref_*.bin
// Prints the largest probability difference, mask agreement and cleaned-value difference per file.
#include "hi_rfi_clean.hpp"

#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) { std::cout << "usage: check_vs_python ref_file.bin [...]\n"; return 2; }
    HiRfi::Cleaner cl;
    int worst = 0;
    for (int a = 1; a < argc; ++a) {
        std::ifstream f(argv[a], std::ios::binary);
        int32_t h[3];
        if (!f.read(reinterpret_cast<char*>(h), sizeof h)) { std::cerr << argv[a] << ": cannot read\n"; worst = 2; continue; }
        const int T = h[0], F = h[1]; const size_t N = size_t(T) * F;
        std::vector<double> P(N), C(N); std::vector<float> prob(N); std::vector<uint8_t> M(N), B(T);
        f.read(reinterpret_cast<char*>(P.data()), N * 8); f.read(reinterpret_cast<char*>(prob.data()), N * 4);
        f.read(reinterpret_cast<char*>(M.data()), N); f.read(reinterpret_cast<char*>(B.data()), T);
        f.read(reinterpret_cast<char*>(C.data()), N * 8);
        if (!f) { std::cerr << argv[a] << ": truncated\n"; worst = 2; continue; }
        HiRfi::Options o; o.skyStream = h[2] != 0;
        HiRfi::Result r = cl.clean(P.data(), T, F, o);
        double dp = 0, dc = 0; size_t agree = 0, nm = 0, nmc = 0; int badDiff = 0;
        for (size_t i = 0; i < N; ++i) {
            dp = std::max(dp, double(std::fabs(r.prob[i] - prob[i])));
            agree += (r.mask[i] == M[i]); nm += M[i]; nmc += r.mask[i];
            if (r.mask[i] == M[i]) dc = std::max(dc, std::fabs(r.cleaned[i] - C[i]) / std::max(std::fabs(C[i]), 1e-30));
        }
        for (int t = 0; t < T; ++t) badDiff += (r.bad[t] != B[t]);
        const double agreePct = 100.0 * double(agree) / double(N);
        std::printf("%s  %dx%d  max|dprob| %.2e  mask agreement %.4f%% (python %zu, c++ %zu flags)  "
                    "bad-spectrum differences %d  max rel. cleaned diff %.2e\n",
                    argv[a], T, F, dp, agreePct, nm, nmc, badDiff, dc);
        if (dp > 1e-3 || agreePct < 99.9) worst = std::max(worst, 1);
    }
    std::cout << (worst == 0 ? "PASS" : "CHECK RESULTS") << "\n";
    return worst;
}
