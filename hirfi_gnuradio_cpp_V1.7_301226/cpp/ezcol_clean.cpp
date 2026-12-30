// ezcol_clean.cpp V1.1_121226 - command-line RFI cleaner for ezCol hydrogen-line files, using hi_rfi_clean.hpp.
// Same behaviour and output format as hi_rfi_clean.py.
//
//   ezcol_clean FILE_OR_FOLDER [more ...] [-o OUTDIR] [--threshold P] [--window N]
//               [--bad-fraction F] [--drop-bad] [--flags] [--weights rfi_unet_weights.bin]
//               [--protect auto|off|sky|channels:a:b|freq:f1:f2|velocity:v1:v2] [--az-offset DEG] [--strong SIGMA]
//
// Hydrogen protection (--protect, default auto): from the header's site, pointing and frequencies the
// tool works out where Galactic HI can be in every spectrum and keeps only strong flags there.
//
// For every input file writes OUTDIR/<name>_cleaned.txt: header lines and unflagged spectra are
// copied byte for byte; only flagged values are replaced. --flags also writes <name>_rfiflags.txt
// listing the flagged channels of each spectrum. A summary line per file goes to the console.
#include "hi_rfi_clean.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

struct Row {
    char kind = 'H';                 // 'H' header/other line, 'A' antenna spectrum, 'R' reference spectrum
    std::string time, raw;
    std::vector<std::string> tok;    // value tokens as written in the file
};

static bool isSpectrumTime(const std::string& s) {
    return s.size() > 2 && std::isdigit((unsigned char)s[0]) && std::isdigit((unsigned char)s[1]) &&
           s.find('T') != std::string::npos;
}

static std::vector<Row> readEzcol(const fs::path& path, int& nchan) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    std::vector<Row> rows;
    std::string line;
    std::map<size_t, int> counts;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        Row r; r.raw = line;
        std::istringstream ss(line);
        std::vector<std::string> parts; std::string p;
        while (ss >> p) parts.push_back(p);
        if (!parts.empty() && isSpectrumTime(parts[0]) && parts.size() > 8) {
            const bool ref = parts.back() == "R";
            r.kind = ref ? 'R' : 'A';
            r.time = parts[0];
            r.tok.assign(parts.begin() + 1, parts.end() - (ref ? 1 : 0));
            counts[r.tok.size()]++;
        }
        rows.push_back(std::move(r));
    }
    if (counts.empty()) throw std::runtime_error(path.string() + ": no spectra found");
    nchan = int(std::max_element(counts.begin(), counts.end(),
                                 [](auto& a, auto& b) { return a.second < b.second; })->first);
    return rows;
}

// site, pointing and frequencies from ezCol header lines (as parse_ezcol_header in hi_rfi_clean.py)
static HiRfi::Sky::Station parseHeader(const std::vector<Row>& rows) {
    HiRfi::Sky::Station st;
    bool lat = false, lon = false, az = false, el = false;
    for (auto& r : rows) {
        if (r.kind != 'H') continue;
        std::istringstream ss(r.raw);
        std::vector<std::string> p; std::string w;
        while (ss >> w) p.push_back(w);
        if (p.empty()) continue;
        try {
            if (p[0] == "lat" && p.size() >= 4) { st.lat = std::stod(p[1]); st.lon = std::stod(p[3]); lat = lon = true; }
            else if (p[0] == "freqMin" && p.size() >= 6) { st.fmin = std::stod(p[1]); st.fmax = std::stod(p[3]); st.hasFreq = true; }
            else if ((p[0] == "az" || p[0] == "azDeg") && p.size() >= 4) { st.az = std::stod(p[1]); st.el = std::stod(p[3]); az = el = true; }
            else if (p[0] == "from")                     // newer ezCol: settings on the first line (only if not set)
                for (size_t k = 0; k + 1 < p.size(); ++k) {
                    if (p[k] == "-ezRAObsLat" && !lat) { st.lat = std::stod(p[k + 1]); lat = true; }
                    else if (p[k] == "-ezRAObsLon" && !lon) { st.lon = std::stod(p[k + 1]); lon = true; }
                    else if (p[k] == "-ezColAzimuth" && !az) { st.az = std::stod(p[k + 1]); az = true; }
                    else if (p[k] == "-ezColElevation" && !el) { st.el = std::stod(p[k + 1]); el = true; }
                }
        } catch (...) {}
    }
    st.hasSite = lat && lon; st.hasPointing = az && el;
    return st;
}

struct Args {
    std::vector<fs::path> inputs;
    fs::path outdir = "rfi_cleaned";
    HiRfi::Options opt;
    bool dropBad = false, flags = false;
    std::string weights;
    std::string protect = "auto";
    double azOffset = 0.0;
};

static void usage() {
    std::cout << "ezcol_clean " << HiRfi::kVersion << " - neural-network RFI removal for ezCol files\n"
              "usage: ezcol_clean FILE_OR_FOLDER [...] [-o OUTDIR] [--threshold P] [--window N]\n"
              "                   [--bad-fraction F] [--drop-bad] [--flags] [--weights FILE.bin]\n"
              "                   [--protect auto|off|sky|channels:a:b|freq:f1:f2|velocity:v1:v2]\n"
              "                   [--az-offset DEG] [--strong SIGMA]\n";
}

static int processFile(const HiRfi::Cleaner& cl, const fs::path& path, const Args& a) {
    int nchan = 0;
    std::vector<Row> rows = readEzcol(path, nchan);
    std::map<size_t, std::vector<std::pair<int, double>>> changes;   // row -> (channel, new value)
    std::set<size_t> drop;
    std::ostringstream info, flagtxt;
    info << path.filename().string() << ":";
    const HiRfi::Sky::Station st = parseHeader(rows);
    for (char kind : {'A', 'R'}) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].kind == kind && int(rows[i].tok.size()) == nchan) idx.push_back(i);
        if (idx.empty()) continue;
        const int T = int(idx.size()), F = nchan;
        std::vector<double> volts(size_t(T) * F);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < F; ++c) volts[size_t(t) * F + c] = std::strtod(rows[idx[t]].tok[c].c_str(), nullptr);
        HiRfi::Options o = a.opt; o.skyStream = (kind == 'A');
        std::vector<uint8_t> band;
        std::string desc;
        if (kind == 'A' && a.protect != "off" && a.protect != "none" && !a.protect.empty() && T >= 8) {
            std::vector<std::string> times;
            for (size_t i : idx) times.push_back(rows[i].time);
            band = HiRfi::Sky::hiBand(T, F, a.protect, st, times, desc, a.azOffset);
            o.hiBand = band.data();
        }
        HiRfi::Result r = cl.cleanVoltages(volts.data(), T, F, o);
        if (!desc.empty()) info << "\n  hydrogen protection: " << desc << " (" << r.hiReleased << " flags released)\n";
        size_t nflag = 0, ngood = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> chans;
            for (int c = 0; c < F; ++c)
                if (r.mask[size_t(t) * F + c]) {
                    changes[idx[t]].push_back({c, r.cleaned[size_t(t) * F + c]});
                    chans.push_back(c);
                }
            if (r.bad[t] && a.dropBad) drop.insert(idx[t]);
            if (!r.bad[t]) { nflag += chans.size(); ngood += F; }
            if (a.flags && !chans.empty()) {
                flagtxt << kind << ' ' << rows[idx[t]].time << (r.bad[t] ? " BAD" : "");
                for (int c : chans) flagtxt << ' ' << c;
                flagtxt << '\n';
            }
        }
        const double pct = ngood ? 100.0 * double(nflag) / double(ngood) : 100.0;
        char buf[160];
        std::snprintf(buf, sizeof buf, "  %s %d spectra, %.4f%% pixels flagged, %d bad spectra",
                      kind == 'A' ? "ant" : "ref", T, pct, r.badSpectra());
        info << buf;
    }
    fs::create_directories(a.outdir);
    const std::string stem = path.stem().string();
    std::ofstream out(a.outdir / (stem + "_cleaned.txt"), std::ios::binary);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (drop.count(i)) continue;
        auto it = changes.find(i);
        if (it == changes.end()) { out << rows[i].raw << '\n'; continue; }
        std::vector<std::string> tk = rows[i].tok;
        char buf[40];
        for (auto& cv : it->second) { std::snprintf(buf, sizeof buf, "%.9g", cv.second); tk[cv.first] = buf; }
        out << rows[i].time;
        for (auto& s : tk) out << ' ' << s;
        if (rows[i].kind == 'R') out << " R";
        out << '\n';
    }
    if (a.flags) {
        std::ofstream ff(a.outdir / (stem + "_rfiflags.txt"), std::ios::binary);
        ff << "# hi_rfi_clean " << HiRfi::kVersion << " flags: stream(A/R) time [BAD] flagged channels\n" << flagtxt.str();
    }
    std::cout << info.str() << std::endl;
    return 0;
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (s == "-h" || s == "--help") { usage(); return 0; }
        else if (s == "-o") a.outdir = next();
        else if (s == "--threshold") a.opt.threshold = std::stod(next());
        else if (s == "--window") a.opt.window = std::stoi(next());
        else if (s == "--bad-fraction") a.opt.badFraction = std::stod(next());
        else if (s == "--drop-bad") a.dropBad = true;
        else if (s == "--flags") a.flags = true;
        else if (s == "--weights") a.weights = next();
        else if (s == "--protect") a.protect = next();
        else if (s == "--az-offset") a.azOffset = std::stod(next());
        else if (s == "--strong") a.opt.strongSigma = std::stod(next());
        else if (fs::is_directory(s)) {
            std::vector<fs::path> v;
            for (auto& e : fs::directory_iterator(s))
                if (e.is_regular_file() && e.path().extension() == ".txt") v.push_back(e.path());
            std::sort(v.begin(), v.end());
            a.inputs.insert(a.inputs.end(), v.begin(), v.end());
        } else a.inputs.push_back(s);
    }
    if (a.inputs.empty()) { usage(); return 2; }
    HiRfi::Cleaner cl;
    if (!a.weights.empty()) {
        std::string err;
        if (!cl.loadWeights(a.weights, &err)) { std::cerr << "weights: " << err << "\n"; return 1; }
    }
    if (!cl.ready()) { std::cerr << "no network weights (built with HIRFI_NO_EMBEDDED_WEIGHTS: use --weights)\n"; return 1; }
    std::cout << "ezcol_clean " << HiRfi::kVersion << ": threshold "
              << (a.opt.threshold < 0 ? cl.threshold() : a.opt.threshold) << "\n";
    int fails = 0;
    for (auto& p : a.inputs) {
        auto t0 = std::chrono::steady_clock::now();
        try { processFile(cl, p, a); }
        catch (const std::exception& e) { std::cerr << p.string() << ": " << e.what() << "\n"; ++fails; continue; }
        std::cout << "    " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    }
    std::cout << "results in " << fs::absolute(a.outdir).string() << "\n";
    return fails ? 1 : 0;
}
