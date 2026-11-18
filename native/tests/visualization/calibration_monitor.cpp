#include "../../apps/calibration_monitor/data.hpp"
#include <iostream>
#include <stdexcept>
#include <chrono>
using namespace calibration_monitor;
static void require(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
int main() {
    const auto root=fs::temp_directory_path()/("battery-monitor-test-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    try {
        SpeedHistory speed;
        speed.add(100., 2000.); // Resumed run: do not count the checkpoint offset.
        speed.add(110., 2120.);
        require(speed.recent()==12. && speed.average()==12.,"Fast interval or resume offset wrong");
        speed.add(120., 2125.);
        require(speed.recent()==.5 && speed.average()==6.25,"Recent rate must reveal slowdown");
        speed.add(120., 2125.);
        require(speed.recent()==.5,"Repeated poll changed speed");
        speed.add(125., 2185.);
        require(speed.recent()==12.,"Recent rate must reveal acceleration");
        const auto path=root/"trajectory.jsonl";
        auto row=[](double t) {return Json{{"time_s",t},{"wall_s",t/5},
            {"batteries",{{"B10",{{"observed_c",100.},{"R2_w",2.},{"internal_short_w",7.}}}}},
            {"shells_c",{{"B10:case:+x",80.}}},
            {"heaters",{{"heater",{{"power_w",5.}}}}}}.dump();};
        {std::ofstream f(path);f<<row(0)<<"\n"<<row(5);}
        TrajectoryReader reader;
        require(reader.poll(path),"Initial sample not read");
        require(reader.curves.time.size()==1,"Partial line must wait for newline");
        require(reader.curves.shell["B10"][0]==80.,"Must use shell, not contents");
        require(reader.curves.contents["B10"][0]==100.,"Contents channel incorrect");
        require(reader.curves.diagnostics["Heater W"][0]==5.,"Heater power incorrect");
        require(reader.curves.diagnostics["Internal short total W"][0]==7.,"ISC power missing");
        require(reader.curves.diagnostics["R2 total W"][0]==2.,"ISC counted again in R2");
        {std::ofstream f(path,std::ios::app);f<<"\n";}
        require(reader.poll(path),"Finished partial line not read");
        require(reader.curves.time.size()==2,"Duplicate or lost sample");
        require(!reader.poll(path),"Unchanged file reread");
        {std::ofstream f(path,std::ios::app);f<<"not json\n"<<row(10)<<"\n"
            <<Json{{"status","completed"}}.dump()<<"\n";}
        reader.poll(path);
        require(reader.curves.time.size()==3,"Malformed row broke reading");
        require(string(reader.terminal,"status")=="completed","Terminal status missing");
        {std::ofstream f(path);f<<row(0)<<"\n";}
        reader.poll(path);
        require(reader.curves.time.size()==1,"Truncation did not reset cursor");
        require(!std::isfinite(reader.speed.recent()),"Truncation retained speed history");
        reader.poll(root/"absent.jsonl");
        require(reader.curves.time.empty(),"Switch to missing trial retained old data");
        fs::create_directory(root/"trial-000");fs::create_directory(root/"trial-001");
        const auto choices=trials(root);
        require(automatic_trial(root,Json{{"active_trial",nullptr}},choices).filename()=="trial-001",
                "Null active trial not handled");
        {std::ofstream f(root/"best.json");f<<Json{{"trial",0}};}
        require(automatic_trial(root,Json::object(),choices).filename()=="trial-000","Best not selected");
        require(automatic_trial(root,Json{{"active_trial","data/run/trial-001"}},choices).filename()=="trial-001",
                "Relative active trial not resolved");
        const auto csv=root/"experiment.csv";
        {std::ofstream f(csv);f<<"time_s,T5_c\r\n0,25\r\n5,30\r\n";}
        auto exp=read_experiment(csv);
        require(exp.time.size()==2 && exp.temperatures["T5"][1]==30.,"CSV/CRLF failure");
        require(interpolate(exp.time,exp.temperatures["T5"],2.5)==27.5,"Interpolation wrong");
        require(std::isnan(interpolate(exp.time,exp.temperatures["T5"],10)),"Must not extrapolate");
        fs::remove_all(root);
        std::cout<<"Calibration monitor data tests passed\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";fs::remove_all(root);return 1;
    }
}

