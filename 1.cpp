#include <bits/stdc++.h>
#include <cctype>
#include "httplib.h"
#include "json.hpp"

using namespace std;
using json = nlohmann::json;

#define MODEL_NAME "qwen3.5:4b"
#define TOKEN_BUDGET 1000
#define CHUNK_SIZE 100
#define CHUNK_OVERLAP 50
#define CHUNK_STEP (CHUNK_SIZE-CHUNK_OVERLAP)
#define TOP_K 3

typedef struct{
    int id;
    string role;
    string content;
    int tokens;
    bool pinned;
    bool summarized = false;
}Msg;

typedef struct{
    vector<Msg> history;
    int TotalTokens = 0;
}MsgQueue;

vector<string> Archive; // STORES ACHIVED CHUNKS Tier 3
MsgQueue History; // Tier 1/2
int ChunkId = 0;
int MsgId = 0;
unordered_map<string, vector<pair<int,int>>> WordFreq; // stores the <chunk id, freq> for each word across all valid chunks

void InsertArchive(string &Msg){
    //transforms all evicted msgs to lowercase and divides it into chunks and stores them in archive
    transform(Msg.begin(), Msg.end(), Msg.begin(), ::tolower); 
    

    for(int i = 0; i<Msg.size(); i+=CHUNK_STEP){
        string Chunk = "";
        unordered_map<string, int> Freq;
        for(int j=i; j<Msg.size() && j<i+CHUNK_SIZE; j++){
            Chunk.push_back(Msg[j]);
        }
        stringstream ss(Chunk);
        string word;
        while(ss >> word){
            word.erase(remove_if(word.begin(), word.end(), [](unsigned char c) {
                return ispunct(c);
            }), word.end()); // Remove Punctuation
            if(word.size() == 0)continue;
            
            Freq[word]++;
        }
        for(auto p: Freq){
            WordFreq[p.first].push_back({ChunkId, p.second});
        }
        Archive.push_back(Chunk);
        ChunkId++;
    }


}

string CallModel(string &prompt){// takes prompt and returns the models responce
    httplib::Client cli("http://localhost:11434");
    cli.set_read_timeout(60, 0); // Give the local model time to load/generate

    json payload = {
        {"model", MODEL_NAME},
        {"messages", {
            {{"role", "user"}, {"content", prompt}}
        }},
        {"stream", false} // Return one complete JSON object instead of chunks
    };

    auto res = cli.Post("/api/chat", payload.dump(), "application/json");
    if (!res) {
        return "[ERROR] Could not connect to Ollama at localhost:11434";
    }
    if (res->status != 200) {
        return "[ERROR] HTTP " + std::to_string(res->status) + ": " + res->body;
    }

    json reply = json::parse(res->body);
    return reply["message"]["content"].get<std::string>();
}

void BuildSummary(vector<Msg> &SummaryQueue, Msg &OrgMsg){
    // builds summary given content and pushes it in Summary Queue OrgMsg is not modified
    Msg NewMsg;
    NewMsg = OrgMsg;
    string prompt = "Summarize this in 1-2 lines, keeping exact error codes, file names, and numbers" + OrgMsg.content;

    NewMsg.content = CallModel(prompt); //replace with actual summary

    NewMsg.tokens = NewMsg.content.size() / 4;//Rough Estimate for now
    NewMsg.summarized = true;
    SummaryQueue.push_back(NewMsg);
}

vector<string> FetchTopK(string Prompt){
    transform(Prompt.begin(), Prompt.end(), Prompt.begin(), ::tolower);
    stringstream ss(Prompt);
    string word;
    vector<int> ChunkScores(ChunkId, 0);
    while(ss >> word){

        word.erase(remove_if(word.begin(), word.end(), [](unsigned char c) {
            return ispunct(c);
        }), word.end()); // Remove Punctuation
        if(word.size() == 0)continue;

        if(WordFreq.find(word) == WordFreq.end()) continue;

        for(auto [cid, freq]: WordFreq[word]){
            ChunkScores[cid] += freq;
        }
    }
    vector<string> TopK;
    priority_queue<pair<int,int>> pq;
    for(int i=0; i<ChunkId; i++) if(ChunkScores[i] > 0) pq.push({ChunkScores[i], i}); //only push if the score for that chunk is > 0

    for(int i=0; i<TOP_K && pq.size()>0; i++) {
        auto [_, id] = pq.top();
        pq.pop();
        TopK.push_back(Archive[id]);
    }

    return TopK;
}
bool AddMsg(Msg &NewMsg){
    
    if(NewMsg.tokens + History.TotalTokens <= TOKEN_BUDGET){
        History.history.push_back(NewMsg);
        History.TotalTokens += NewMsg.tokens;
        return true;
    }

    int HistorySize = History.history.size();
    int idx = 0;
    vector<int> EvictedIdxs;
    int EvictedCap = 0;
    
    vector<Msg> SummaryQueue;
    while(idx < HistorySize){   
        if(!History.history[idx].pinned && !History.history[idx].summarized){
            int AddedCap = History.history[idx].tokens;
            BuildSummary(SummaryQueue, History.history[idx]);

            AddedCap -= SummaryQueue.back().tokens;
            EvictedIdxs.push_back(idx);
            EvictedCap += AddedCap;

        }
        if(EvictedCap + TOKEN_BUDGET - History.TotalTokens>= NewMsg.tokens){ //Commit Once enough capacity is present
            
            History.TotalTokens = History.TotalTokens - EvictedCap + NewMsg.tokens;
            History.history.push_back(NewMsg);
            int SummaryQueueIdx = 0;
            for(int Evicidx: EvictedIdxs){
                InsertArchive(History.history[Evicidx].content);
                History.history[Evicidx] = SummaryQueue[SummaryQueueIdx];
                SummaryQueueIdx++;
            }
            return true;
        }
        idx++;
    }

    return false; // NewMsg could not be inserted even after all possible evictions..

}

string SendMsg(string Prompt){
    string context = "";
    if(History.TotalTokens > 0) context = "RECENT CONTEXT: \n";
    for(auto &msg: History.history){ // Tier 1/2 
        context += msg.content;
        context += "\n\n";
    }
    vector<string> chunks = FetchTopK(Prompt);
    context += "OLDER CONTEXT: \n";
    for(string chunk: chunks){ // Tier 3
        context += chunk;
        context += "\n\n";
    }

    Msg UserMsg = {};
    UserMsg.id = MsgId++;
    UserMsg.content = Prompt;
    UserMsg.pinned = false;
    UserMsg.role = "User";
    UserMsg.summarized = false;
    UserMsg.tokens = UserMsg.content.size() / 4;
    cout<<"Msg Sent To Model: "<<Prompt<<endl;
    AddMsg(UserMsg); // Add the user msg to history

    
    Prompt = context + "ACTUAL NEW PROMPT: \n" + Prompt;

    cout<<"Msg Sent To Model: "<<Prompt<<endl;
    string reply = CallModel(Prompt);
    Msg ModelMsg = {};
    ModelMsg.id = MsgId++;
    ModelMsg.content = reply;
    ModelMsg.pinned = false;
    ModelMsg.role = "Model";
    ModelMsg.summarized = false;
    ModelMsg.tokens = ModelMsg.content.size() / 4;
    AddMsg(ModelMsg);// Add model reply to history

    return reply;
}

void printState(const MsgQueue &q) {
    cout << "TotalTokens=" << q.TotalTokens << "/" << TOKEN_BUDGET
         << " | ArchiveSize=" << Archive.size() << " | IDs: ";
    for (const auto &m : q.history) {
        cout << m.id << (m.pinned ? "(P)" : "") << (m.summarized ? "(S)" : "")
             << "[" << m.tokens << "] ";
    }
    cout << "\n";
}

int main() {
    string input;
    while(1){
        cout << "\nEnter Prompt: ";
        
        if (!getline(cin, input) || input == "exit") break;
        if (input.empty()) continue;

        cout << "\nQwen: " << SendMsg(input) << "\n";
        printState(History);
    }
    return 0;
}
