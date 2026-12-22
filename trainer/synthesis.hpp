#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace cerebra {
using namespace std;
using P = filesystem::path;
using Pair = pair<string, string>;
using Data = vector<Pair>;

inline vector<string> words(string s, bool fold = false) {
  if (fold) {
    for (size_t i = 0; i < s.size(); ++i) {
      unsigned char a = s[i], b = i + 1 < s.size() ? s[i + 1] : 0;
      if (a == '?' || a == '!' || a == '.' || a == ',')
        s[i] = ' ';
      if (a >= 'A' && a <= 'Z')
        s[i] += 32;
      if (a == 208 && b >= 144 && b <= 175) {
        s[i] = char(208 + (b >= 160));
        s[++i] = char(b < 160 ? b + 32 : b - 32);
      } else if (a == 208 && b == 129) {
        s[i] = char(209);
        s[++i] = char(145);
      }
    }
  }
  istringstream in(s);
  vector<string> r;
  while (in >> s)
    r.push_back(s);
  return r;
}
inline Data readData(const P &path) {
  ifstream in(path);
  Data data;
  string line;
  while (getline(in, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    auto pos = line.find('\t');
    if (line.size() > 8192 || pos == string::npos ||
        line.find('\t', pos + 1) != string::npos ||
        words(line.substr(0, pos), true).empty() ||
        words(line.substr(pos + 1)).empty() ||
        words(line.substr(pos + 1)).size() > 64 || data.size() >= 5000)
      throw runtime_error("Ошибка TSV около примера " +
                          to_string(data.size() + 1));
    data.emplace_back(line.substr(0, pos), line.substr(pos + 1));
  }
  if (!in.eof() || data.empty())
    throw runtime_error("Проверь файл примеров");
  return data;
}
// Conditional next-word network. Sparse inputs share a trainable hidden layer.
class Synthesis {
  static constexpr int H = 48;
  using Row = array<float, H>;
  map<string, int> ids;
  vector<string> tokens;
  vector<Row> x, w;
  int id(const string &s, bool add = false) {
    auto it = ids.find(s);
    if (it != ids.end())
      return it->second;
    if (!add)
      return -1;
    if (tokens.size() >= 8192)
      throw runtime_error("Словарь больше 8192 токенов");
    int k = int(tokens.size());
    tokens.push_back(s);
    ids[s] = k;
    return k;
  }
  vector<int> prompt(const string &q) {
    vector<int> v;
    for (auto &t : words(q, true)) {
      int k = id(t);
      if (k >= 0)
        v.push_back(k);
    }
    return v;
  }
  // Cross entropy gradient, one SGD update per target word.
  int step(const vector<int> &v, int prev, int pos, int target = -1,
           double *loss = nullptr) {
    Row h{}, grad{};
    int n = int(tokens.size());
    float scale = 1.f / sqrtf(float(v.size()));
    for (int j = 0; j < H; j++) {
      float a = x[n + prev][j] + x[2 * n + pos][j];
      for (int k : v)
        a += x[k][j] * scale;
      h[j] = tanhf(a);
    }
    vector<float> p(n);
    for (int k = 0; k < n; k++)
      for (int j = 0; j < H; j++)
        p[k] += w[k][j] * h[j];
    int best = int(max_element(p.begin(), p.end()) - p.begin());
    if (target < 0)
      return best;
    float m = p[best], sum = 0;
    for (auto &f : p) {
      f = expf(f - m);
      sum += f;
    }
    *loss -= log(max(1.e-30f, p[target] / sum));
    for (int k = 0; k < n; k++) {
      float delta = (p[k] / sum - (k == target)) * 0.065f;
      for (int j = 0; j < H; j++) {
        grad[j] += delta * w[k][j];
        w[k][j] -= delta * h[j];
      }
    }
    for (int j = 0; j < H; j++) {
      float g = grad[j] * (1 - h[j] * h[j]);
      x[n + prev][j] -= g;
      x[2 * n + pos][j] -= g;
      for (int k : v)
        x[k][j] -= scale * g;
    }
    return best;
  }

public:
  size_t parameters() const { return H * (x.size() + w.size()); }
  vector<double> train(const Data &data, int epochs) {
    if (data.empty() || epochs < 1 || epochs > 500)
      throw runtime_error("Проверь число эпох");
    *this = Synthesis{};
    id("", true);
    vector<pair<vector<int>, vector<int>>> rows;
    for (auto &[q, a] : data) {
      for (auto &t : words(q, true))
        id(t, true);
      vector<int> answer;
      for (auto &t : words(a))
        answer.push_back(id(t, true));
      if (answer.empty() || answer.size() > 64 || prompt(q).empty())
        throw runtime_error("Недопустимый пример");
      answer.push_back(0);
      rows.emplace_back(prompt(q), answer);
    }
    mt19937 rng(42);
    uniform_real_distribution<float> randWeight(-.12f, .12f);
    x.resize(2 * tokens.size() + 65);
    w.resize(tokens.size());
    for (auto layer : {&x, &w})
      for (auto &r : *layer)
        for (auto &f : r)
          f = randWeight(rng);
    vector<double> losses;
    for (int e = 0; e < epochs; e++) {
      shuffle(rows.begin(), rows.end(), rng);
      double loss = 0;
      int count = 0;
      for (auto &[v, a] : rows) {
        int prev = 0, pos = 0;
        for (int k : a) {
          step(v, prev, pos++, k, &loss);
          prev = k;
          ++count;
        }
      }
      losses.push_back(loss / count);
    }
    return losses;
  }
  string chat(const string &q) {
    auto v = prompt(q);
    if (v.empty() || v.size() != words(q, true).size())
      return "Есть незнакомые слова. Добавь пример для обучения.";
    string s;
    int prev = 0;
    for (int i = 0; i < 64; i++) {
      prev = step(v, prev, i);
      if (!prev)
        break;
      if (i)
        s += ' ';
      s += tokens[prev];
    }
    return s.empty() ? "Недостаточно данных." : s;
  }
  void save(const P &path) const {
    ofstream out(path);
    out.exceptions(ios::failbit | ios::badbit);
    out << "SYN2 " << tokens.size() << '\n' << setprecision(9);
    for (auto &t : tokens)
      out << quoted(t) << '\n';
    for (auto layer : {&x, &w})
      for (auto &r : *layer) {
        for (auto f : r)
          out << f << ' ';
        out << '\n';
      }
    out.close();
  }
  static Synthesis load(const P &path) {
    Synthesis model;
    ifstream in(path);
    string tag;
    int n;
    if (!(in >> tag >> n) || tag != "SYN2" || n < 2 || n > 8192)
      throw runtime_error("Неверная модель");
    for (int i = 0; i < n; i++) {
      string s;
      if (!(in >> quoted(s)) || model.id(s, true) != i || (i == 0) != s.empty())
        throw runtime_error("Ошибка словаря");
    }
    model.x.resize(2 * n + 65);
    model.w.resize(n);
    for (auto layer : {&model.x, &model.w})
      for (auto &r : *layer)
        for (auto &f : r)
          if (!(in >> f) || !isfinite(f) || abs(f) > 100)
            throw runtime_error("Ошибка весов");
    return model;
  }
};
} // namespace cerebra
