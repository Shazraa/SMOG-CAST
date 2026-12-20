// SmogCast serial baseline – PROFILE build for A1.4 (times each part separately).
// Build: g++ -O2 -std=c++17 smogcast_profile.cpp -o smogcast_profile
// Run:   ./smogcast_profile <S|M|L> <reps>
// Original A1.3 header: 2D advection-diffusion-decay, 5-point stencil,
// first-order upwind advection, double buffering. Build: g++ -O2 -std=c++17 smogcast_serial.cpp -o smogcast_serial
// Run:   ./smogcast_serial <S|M|L|XL> <reps> <outprefix>
// NOTE: wind/emission/population here are a STAND-IN generator. Replace gen_*() with
// the instructor's generator/input loader before reporting any official numbers.
#include <bits/stdc++.h>
using namespace std;
struct Tier { const char* name; int N; double dx; int steps; };
static const Tier TIERS[] = {{"S",120,1000,1200},{"M",480,250,5232},{"L",1200,100,15360},{"XL",2400,50,38400}};
static const double K = 50.0, LAM = 1e-5, TH1 = 150.0, TH2 = 250.0;
static const int HOURS = 48, ND = 3, TOPK = 20;

struct DStat { int hour, d; double mean, mx, expo; long n150, n250; };
struct Hot { int hour, rank, i, j; double v; };

static double cin_t(double t) { // eastern-boundary crop-burning inflow (ug/m3), time varying
    double h = t / 3600.0;
    return 120.0 + 130.0 * max(0.0, sin(2 * M_PI * (h - 6.0) / 24.0));
}
static void gen_static(int N, double dx, vector<double>& src, vector<double>& pop) {
    src.assign((size_t)N * N, 0); pop.assign((size_t)N * N, 0);
    double L = N * dx, cx = L / 2, cy = L / 2, sg = L / 6;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        double x = (j + .5) * dx - cx, y = (i + .5) * dx - cy, r2 = x * x + y * y;
        double g = exp(-r2 / (2 * sg * sg));
        src[(size_t)i * N + j] = 0.0004 + 0.002 * g;               // traffic/background ug/m3/s
        pop[(size_t)i * N + j] = 50 + 950 * g;                     // population density
    }
    const double kx[5] = {.30,.55,.70,.40,.80}, ky[5] = {.35,.60,.25,.75,.50};
    for (int k = 0; k < 5; k++) {                                  // kilns/industry point sources
        int i = (int)(ky[k] * N), j = (int)(kx[k] * N);
        src[(size_t)i * N + j] += 0.05 * (1000.0 / dx) * (1000.0 / dx) * 0.01;
    }
}
static void gen_wind(int N, int h, vector<double>& u, vector<double>& v) { // hourly, |u|,|v|<=3
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        double y = (i + .5) / N;
        u[(size_t)i * N + j] = -2.5 * (0.9 + 0.1 * sin(2 * M_PI * y));
        v[(size_t)i * N + j] = 1.5 * cos(2 * M_PI * h / 48.0) * (1 - 0.3 * y);
    }
}
static void step(int N, double dx, double dt, double cin, const vector<double>& c, vector<double>& cn,
                 const vector<double>& u, const vector<double>& v, const vector<double>& s) {
    double idx = 1.0 / dx, idx2 = 1.0 / (dx * dx);
    for (int i = 0; i < N; i++) {
        const double* cc = &c[(size_t)i * N];
        const double* cs = &c[(size_t)(i > 0 ? i - 1 : i) * N];      // south (i-1), zero-gradient
        const double* cnn = &c[(size_t)(i < N - 1 ? i + 1 : i) * N]; // north (i+1)
        for (int j = 0; j < N; j++) {
            size_t k = (size_t)i * N + j;
            double C = cc[j], W = j > 0 ? cc[j - 1] : C, E = j < N - 1 ? cc[j + 1] : cin;
            double S_ = cs[j], N_ = cnn[j];
            double uu = u[k], vv = v[k];
            double ax = uu > 0 ? uu * (C - W) * idx : uu * (E - C) * idx;
            double ay = vv > 0 ? vv * (C - S_) * idx : vv * (N_ - C) * idx;
            double lap = (E + W + N_ + S_ - 4 * C) * idx2;
            cn[k] = C + dt * (-ax - ay + K * lap - LAM * C + s[k]);
        }
    }
}
static void stats(int N, int hour, const vector<double>& c, const vector<double>& pop,
                  vector<DStat>& ds, vector<Hot>& hs) {
    double sum[ND * ND] = {0}, mx[ND * ND], pw[ND * ND] = {0}, pp[ND * ND] = {0};
    long n1[ND * ND] = {0}, n2[ND * ND] = {0}, cnt[ND * ND] = {0};
    for (int d = 0; d < ND * ND; d++) mx[d] = -1e300;
    vector<pair<double,int>> all((size_t)N * N);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        size_t k = (size_t)i * N + j; int d = (i * ND / N) * ND + (j * ND / N); double C = c[k];
        sum[d] += C; cnt[d]++; mx[d] = max(mx[d], C); pw[d] += pop[k] * C; pp[d] += pop[k];
        n1[d] += C > TH1; n2[d] += C > TH2; all[k] = {C, (int)k};
    }
    for (int d = 0; d < ND * ND; d++) ds.push_back({hour, d, sum[d] / cnt[d], mx[d], pw[d] / pp[d], n1[d], n2[d]});
    partial_sort(all.begin(), all.begin() + TOPK, all.end(), [](auto& a, auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second; }); // deterministic ties
    for (int r = 0; r < TOPK; r++) hs.push_back({hour, r + 1, all[r].second / N, all[r].second % N, all[r].first});
}
int main(int argc, char** argv) {
    string tn = argc > 1 ? argv[1] : "S"; int reps = argc > 2 ? atoi(argv[2]) : 3;
    string out = argc > 3 ? argv[3] : "profile_out";
    const Tier* T = nullptr; for (auto& t : TIERS) if (tn == t.name) T = &t;
    if (!T) { fprintf(stderr, "tier must be S|M|L|XL\n"); return 1; }
    int N = T->N; double dx = T->dx; int steps = T->steps, spp = steps / HOURS; double dt = 3600.0 / spp;
    double dtmax = 0.9 / ((3.0 + 3.0) / dx + 4 * K / (dx * dx));
    if (steps % HOURS || dt > dtmax) { fprintf(stderr, "bad dt %.3f > %.3f\n", dt, dtmax); return 1; }
    fprintf(stderr, "tier %s N=%d dx=%.0f steps=%d dt=%.4f (dtmax %.4f)\n", T->name, N, dx, steps, dt, dtmax);
    vector<double> src, pop; gen_static(N, dx, src, pop);
    vector<double> best_times; vector<DStat> ds; vector<Hot> hs; double fsum = 0, fsq = 0;
    for (int r = 0; r < reps; r++) {
        vector<double> a((size_t)N * N, 0.0), b((size_t)N * N, 0.0), u((size_t)N * N), v((size_t)N * N);
        ds.clear(); hs.clear();
        double tw = 0, ts = 0, tr = 0;                               // wind, stencil, reductions
        auto t0 = chrono::steady_clock::now();                       // ---- timed region start
        for (int h = 0; h < HOURS; h++) {
            auto a0 = chrono::steady_clock::now();
            gen_wind(N, h, u, v);
            auto a1 = chrono::steady_clock::now();
            for (int s = 0; s < spp; s++) {
                double t = ((double)h * spp + s) * dt;
                step(N, dx, dt, cin_t(t), a, b, u, v, src); a.swap(b);
            }
            auto a2 = chrono::steady_clock::now();
            stats(N, h + 1, a, pop, ds, hs);
            auto a3 = chrono::steady_clock::now();
            tw += chrono::duration<double>(a1 - a0).count();
            ts += chrono::duration<double>(a2 - a1).count();
            tr += chrono::duration<double>(a3 - a2).count();
        }
        auto t1 = chrono::steady_clock::now();                       // ---- timed region end
        double sec = chrono::duration<double>(t1 - t0).count();
        best_times.push_back(sec);
        printf("rep %d: total %.4f s | stencil %.4f s (%.2f%%) | reductions %.4f s (%.2f%%) | wind %.4f s (%.2f%%)\n",
               r + 1, sec, ts, 100*ts/sec, tr, 100*tr/sec, tw, 100*tw/sec);
        fsum = 0; fsq = 0; for (double x : a) { fsum += x; fsq += x * x; }
    }
    double mn = *min_element(best_times.begin(), best_times.end());
    double cells = (double)N * N * steps;
    printf("tier=%s reps=%d min_s=%.4f cell_updates=%.3e Mcells_per_s=%.1f\n", T->name, reps, mn, cells, cells / mn / 1e6);
    FILE* f = fopen((out + "_stats.csv").c_str(), "w");
    fprintf(f, "hour,district,mean,max,exposure,n150,n250\n");
    for (auto& s : ds) fprintf(f, "%d,%d,%.17g,%.17g,%.17g,%ld,%ld\n", s.hour, s.d, s.mean, s.mx, s.expo, s.n150, s.n250);
    fclose(f);
    f = fopen((out + "_hot.csv").c_str(), "w"); fprintf(f, "hour,rank,i,j,value\n");
    for (auto& h : hs) fprintf(f, "%d,%d,%d,%d,%.17g\n", h.hour, h.rank, h.i, h.j, h.v);
    fclose(f);
    f = fopen((out + "_final.txt").c_str(), "w"); fprintf(f, "sum=%.17g\nsumsq=%.17g\n", fsum, fsq); fclose(f);
    return 0;
}
