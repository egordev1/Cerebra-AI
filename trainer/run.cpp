#include "learning.hpp"
using namespace cerebra;
int main()try{
 auto data=readData("out/data.tsv");
 auto addition=readData("incoming.tsv");
 if(addition.size()!=1||!mergeExample(data,addition.front(),false))return 2;
 learnChecked(data,120,"trial.syn");
 filesystem::rename("trial.syn","out/model.syn");
 ofstream out("out/data.tsv");out.exceptions(ios::failbit|ios::badbit);
 for(auto&p:data)out<<p.first<<'\t'<<p.second<<'\n';
 out.close();cout<<data.size()<<" examples checked\n";
}catch(const exception&e){cerr<<e.what();return 1;}
