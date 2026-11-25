// align topic logs onto action times
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Table {
  std::vector<std::string> cols;
  std::vector<std::vector<double>> rows;
  int col(const std::string& n) const {
    for (size_t i = 0; i < cols.size(); ++i)
      if (cols[i] == n) return int(i);
    return -1;
  }
};

static bool readCsv(const std::string& path, Table& t) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line, cell;
  std::getline(f, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::stringstream hs(line);
  while (std::getline(hs, cell, ',')) t.cols.push_back(cell);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::vector<double> r;
    std::stringstream ss(line);
    while (std::getline(ss, cell, ',')) r.push_back(cell.empty() ? NAN : std::stod(cell));
    if (r.size() == t.cols.size()) t.rows.push_back(r);
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: stream_sync <episode_dir> <out.csv> [options]\n");
    return 1;
  }
  std::string dir = argv[1], out = argv[2], stamp = "recv";
  double act_off = 0, obj_off = 0, drop = 0, max_age = 0.25;
  unsigned seed = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--act_offset") act_off = std::stod(v);
    else if (k == "--obj_offset") obj_off = std::stod(v);
    else if (k == "--obj_drop") drop = std::stod(v);
    else if (k == "--max_age") max_age = std::stod(v);
    else if (k == "--seed") seed = unsigned(std::stoul(v));
    else if (k == "--stamp") stamp = v;
  }

  Table js, obj, act;
  if (!readCsv(dir + "/joint_states.csv", js) || !readCsv(dir + "/object_pose.csv", obj) ||
      !readCsv(dir + "/action.csv", act)) {
    std::fprintf(stderr, "missing topic csv in %s\n", dir.c_str());
    return 1;
  }
  auto byTime = [](const std::vector<double>& a, const std::vector<double>& b) { return a[0] < b[0]; };
  std::stable_sort(js.rows.begin(), js.rows.end(), byTime);
  std::stable_sort(act.rows.begin(), act.rows.end(), byTime);

  int sc = obj.col(stamp == "recv" ? "recv" : "t");
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> uni(0, 1);
  std::vector<std::vector<double>> objs;
  for (auto r : obj.rows) {
    if (uni(rng) < drop) continue;
    r[sc] += obj_off;
    objs.push_back(r);
  }
  std::stable_sort(objs.begin(), objs.end(), [&](const auto& a, const auto& b) { return a[sc] < b[sc]; });

  struct Hold {
    Table tab;
    std::string prefix;
    size_t i = 0;
    std::vector<double> last;
  };
  std::vector<Hold> holds;
  for (auto [file, prefix] : {std::pair<std::string, std::string>{"contact", "contact_"}, {"object_truth", "truth_"}}) {
    Hold h;
    if (!readCsv(dir + "/" + file + ".csv", h.tab)) continue;
    std::stable_sort(h.tab.rows.begin(), h.tab.rows.end(), byTime);
    h.prefix = prefix;
    h.last.assign(h.tab.cols.size() - 1, 0.0);
    holds.push_back(h);
  }

  std::ofstream od(out + ".obj.csv");
  od.precision(9);
  for (size_t i = 0; i < obj.cols.size(); ++i) od << (i ? "," : "") << obj.cols[i];
  od << '\n';
  for (const auto& r : objs) {
    for (size_t i = 0; i < r.size(); ++i) od << (i ? "," : "") << r[i];
    od << '\n';
  }

  const int nj = int(js.cols.size()) - 1;
  const int na = int(act.cols.size()) - 1;
  int ox = obj.col("x"), oy = obj.col("y"), oyaw = obj.col("yaw"), ot = obj.col("t");

  std::ofstream f(out);
  f.precision(9);
  f << "t";
  for (int i = 1; i <= nj; ++i) f << ',' << js.cols[i];
  f << ",obj_x,obj_y,obj_yaw,obj_age,obj_valid";
  for (const auto& h : holds)
    for (size_t i = 1; i < h.tab.cols.size(); ++i) f << ',' << h.prefix << h.tab.cols[i];
  for (int i = 1; i <= na; ++i) f << ',' << act.cols[i];
  f << '\n';

  int frames = 0, valid = 0, js_out = 0;
  double age_sum = 0, max_js_gap = 0;
  for (size_t k = 1; k < js.rows.size(); ++k) max_js_gap = std::max(max_js_gap, js.rows[k][0] - js.rows[k - 1][0]);

  size_t oi = 0;
  std::vector<double> last_obj(3, 0.0);
  double last_stamp = -1e9;
  bool have = false;
  for (const auto& a : act.rows) {
    double t = a[0] + act_off;
    auto it = std::lower_bound(js.rows.begin(), js.rows.end(), t,
                               [](const std::vector<double>& r, double v) { return r[0] < v; });
    std::vector<double> q(nj);
    if (it == js.rows.begin() || it == js.rows.end()) {
      const auto& r = it == js.rows.end() ? js.rows.back() : js.rows.front();
      for (int i = 0; i < nj; ++i) q[i] = r[i + 1];
      ++js_out;
    } else {
      const auto &r1 = *it, &r0 = *(it - 1);
      double s = (t - r0[0]) / std::max(r1[0] - r0[0], 1e-9);
      for (int i = 0; i < nj; ++i) q[i] = (1 - s) * r0[i + 1] + s * r1[i + 1];
    }
    while (oi < objs.size() && objs[oi][sc] <= t) {
      last_obj = {objs[oi][ox], objs[oi][oy], objs[oi][oyaw]};
      last_stamp = objs[oi][ot] + (stamp == "recv" ? 0 : obj_off);
      have = true;
      ++oi;
    }
    double age = have ? t - last_stamp : 1e3;
    int ok = have && age <= max_age;
    f << t;
    for (double v : q) f << ',' << v;
    f << ',' << last_obj[0] << ',' << last_obj[1] << ',' << last_obj[2] << ',' << std::min(age, 1e3) << ',' << ok;
    for (auto& h : holds) {
      while (h.i < h.tab.rows.size() && h.tab.rows[h.i][0] <= t) {
        h.last.assign(h.tab.rows[h.i].begin() + 1, h.tab.rows[h.i].end());
        ++h.i;
      }
      for (double v : h.last) f << ',' << v;
    }
    for (int i = 1; i <= na; ++i) f << ',' << a[i];
    f << '\n';
    ++frames;
    valid += ok;
    if (have) age_sum += age;
  }
  std::printf("{\"frames\":%d,\"obj_valid_frac\":%.4f,\"obj_mean_age\":%.4f,\"js_max_gap\":%.4f,\"js_extrapolated\":%d,\"obj_msgs\":%zu}\n",
              frames, frames ? double(valid) / frames : 0.0, valid ? age_sum / frames : 0.0, max_js_gap, js_out,
              objs.size());
  return 0;
}
