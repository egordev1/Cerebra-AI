#pragma once
#include "synthesis.hpp"
namespace cerebra {
inline vector<string> key(const string &q) {
  auto k = words(q, true);
  sort(k.begin(), k.end());
  return k;
}
inline bool mergeExample(Data &data, const Pair &p, bool replace) {
  auto k = key(p.first);
  if (k.empty() || words(p.second).empty() || words(p.second).size() > 64)
    throw runtime_error("Проверь вопрос и длину ответа (до 64 слов)");
  for (auto &row : data)
    if (key(row.first) == k) {
      if (!replace || row.second == p.second)
        return false;
      row = p;
      return true;
    }
  data.push_back(p);
  return true;
}
inline vector<double> learnChecked(const Data &data, int epochs,
                                   const P &temp) {
  map<vector<string>, string> unique;
  for (auto &row : data) {
    auto r = unique.emplace(key(row.first), row.second);
    if (!r.second && r.first->second != row.second)
      throw runtime_error("Конфликт ответов на один набор слов: " + row.first);
  }
  Synthesis next;
  auto losses = next.train(data, epochs);
  next.save(temp);
  auto saved = Synthesis::load(temp);
  for (auto &row : data)
    if (saved.chat(row.first) != row.second)
      throw runtime_error("Версия отклонена. Не воспроизведён пример: " +
                          row.first);
  return losses;
}
} // namespace cerebra
