#include <GLFW/glfw3.h>
#include <imgui.h>
#include <implot.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include "data.hpp"
#include <array>
#include <chrono>
#include <cstdio>

using namespace calibration_monitor;
static void line(const std::string& label, const std::vector<double>& x,
                 const Series& series, const std::string& key) {
    auto it=series.find(key);
    if(it!=series.end() && !x.empty())
        ImPlot::PlotLine(label.c_str(),x.data(),it->second.data(),
                        static_cast<int>(std::min(x.size(),it->second.size())));
}
int main(int argc, char** argv) {
    if(argc<2 || argc>3) {
        std::fprintf(stderr,"Usage: %s RUN_DIRECTORY [EXPERIMENT_CSV]\n",argv[0]);return 2;
    }
    fs::path folder=fs::absolute(argv[1]);
    if(!fs::is_directory(folder)) {std::fprintf(stderr,"Run directory does not exist\n");return 2;}
    fs::path csv=argc==3 ? fs::path(argv[2]) : fs::path(BATTERY_MONITOR_EXPERIMENT);
    auto experiment=read_experiment(csv);
    // Keep archived snapshot-format runs viewable.
    const auto old_exp=read_object(folder/"experiment.json");
    if(!old_exp.empty() && argc==2) {
        experiment={}; experiment.time=values(old_exp,"time_s");
        for(int i=1;i<=9;++i) {auto key="T"+std::to_string(i); experiment.temperatures[key]=values(old_exp,key);}
    }
    if(!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    auto* window=glfwCreateWindow(1400,950,"BatterySim | Calibration monitor",nullptr,nullptr);
    if(!window){glfwTerminate();return 1;}
    glfwMakeContextCurrent(window);glfwSwapInterval(1);
    ImGui::CreateContext();ImPlot::CreateContext();ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename=nullptr;ImGui::GetIO().FontGlobalScale=1.25f;
    ImGui_ImplGlfw_InitForOpenGL(window,true);ImGui_ImplOpenGL3_Init("#version 330");
    TrajectoryReader reader;
    Json status=Json::object(),result=Json::object();
    Curves curves;
    std::vector<fs::path> choices;
    fs::path selected;
    std::array<bool,9> sensors{};sensors[3]=sensors[4]=true;
    std::array<bool,30> cells{};cells[10]=cells[17]=cells[18]=true;
    bool follow=true,contents=false,auto_fit=true,details=false,follow_ranges=true;
    int range=folder.filename().string().find("heater")!=std::string::npos ? 1 : 0;
    auto last=std::chrono::steady_clock::time_point{}, last_data=std::chrono::steady_clock::now();
    double score_start=600.;
    std::vector<double> error;
    while(!glfwWindowShouldClose(window)) {
        // Read telemetry at 1 Hz; idle display at <=10 Hz. No solver synchronization.
        glfwWaitEventsTimeout(.1);
        auto now=std::chrono::steady_clock::now();
        if(now-last>std::chrono::seconds(1)) {
            status=read_object(folder/"status.json");choices=trials(folder);
            auto target=follow ? automatic_trial(folder,status,choices) : selected;
            if(target!=selected) {selected=target;auto_fit=true;last_data=now;}
            if(reader.poll(selected/"trajectory.jsonl")) {
                last_data=now;
                if(follow_ranges) auto_fit=true;
            }
            curves=reader.curves;result=read_object(selected/"result.json");
            if(choices.empty() && fs::exists(folder/"live.json")) {
                auto legacy=read_object(folder/"live.json");
                curves.time=values(legacy,"time_s");curves.contents.clear();curves.shell.clear();
                const auto legacy_cells=object(legacy,"cells");
                for(const auto& [key,value] : legacy_cells.items())
                    curves.contents[key]=values(legacy_cells,key);
                contents=true;
            }
            score_start=number(status,"score_start_s",600.);
            error.clear();
            auto found=curves.shell.find("B10");auto ref=experiment.temperatures.find("T5");
            if(found!=curves.shell.end() && ref!=experiment.temperatures.end())
                for(std::size_t i=0;i<curves.time.size();++i)
                    error.push_back(found->second[i]-interpolate(experiment.time,ref->second,curves.time[i]));
            last=now;
        }
        ImGui_ImplOpenGL3_NewFrame();ImGui_ImplGlfw_NewFrame();ImGui::NewFrame();
        ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("Calibration",nullptr,ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoCollapse);
        ImGui::TextWrapped("Run: %s",folder.filename().c_str());
        auto state=string(status,"status","waiting");
        ImGui::Text("Search: %s | Stage: %s",state.c_str(),string(status,"stage","unknown").c_str());
        ImGui::Checkbox("Follow active trial",&follow);ImGui::SameLine();
        ImGui::SetNextItemWidth(230);
        if(ImGui::BeginCombo("Trial",selected.filename().c_str())) {
            for(const auto& trial:choices)
                if(ImGui::Selectable(trial.filename().c_str(),trial==selected)) {
                    selected=trial;follow=false;last={};auto_fit=true;
                }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if(ImGui::Button("Reset plot")) auto_fit=true;
        ImGui::SameLine();
        if(ImGui::Checkbox("Follow data ranges",&follow_ranges)) auto_fit=true;
        const double t=curves.time.empty()?0.:curves.time.back();
        const double wall=number(reader.latest,"wall_s",number(result,"wall_s",0.));
        ImGui::Text("Simulated %.1f s | Compute wall %.1f s | %zu samples",
                    t,wall,curves.time.size());
        if(std::isfinite(reader.speed.recent()))
            ImGui::Text("Recent %.2fx realtime (last %.1f s compute) | Whole run average %.2fx",
                        reader.speed.recent(),reader.speed.recent_span(),reader.speed.average());
        else ImGui::TextUnformatted("Speed: waiting for two timed samples");
        ImGui::Text("Selected trial: %s | Data unchanged for %.0f s",
                    string(result,"status",reader.terminal.empty()?"in progress / waiting":string(reader.terminal,"status","ended")).c_str(),
                    std::chrono::duration<double>(now-last_data).count());
        if(state!="running") ImGui::TextColored({1.f,.75f,.2f,1.f},"Search is not running. Displaying saved results.");
        if(!experiment.error.empty()) ImGui::TextWrapped("%s",experiment.error.c_str());
        if(!reader.warning.empty()) ImGui::TextWrapped("%s",reader.warning.c_str());
        auto reason=string(result,"reason",string(status,"error",string(status,"reason")));
        if(!reason.empty()) ImGui::TextColored({1,.5f,.3f,1},"Reason: %s",reason.c_str());
        if(!error.empty()) {
            double sum=0.,max=0.;int n=0;
            for(std::size_t i=0;i<error.size();++i)
                if(curves.time[i]>=score_start && curves.time[i]<=1500 && std::isfinite(error[i])) {
                    sum+=error[i]*error[i];max=std::max(max,std::abs(error[i]));++n;
                }
            if(n) ImGui::Text("B10 shell / T5 warmup %.0f..%.0f s: RMSE %.2f K | max %.2f K",
                            score_start,std::min(t,1500.),std::sqrt(sum/n),max);
        }
        ImGui::TextWrapped("Shell +x is a TC proxy, not a confirmed sensor location. T5: heated cell; other TC mappings uncertain.");
        if(ImGui::CollapsingHeader("Curves and trial parameters")) {
            for(int i=0;i<9;++i) {
                auto name="T"+std::to_string(i+1);ImGui::Checkbox(name.c_str(),&sensors[i]);
                if(i<8) ImGui::SameLine();
            }
            for(int i=0;i<30;++i) {
                char name[6];std::snprintf(name,sizeof name,"B%02d",i);ImGui::Checkbox(name,&cells[i]);
                if(i%10!=9) ImGui::SameLine();
            }
            const auto parameters=object(result,"parameters");
            for(const auto& [key,value] : parameters.items())
                if(value.is_number()) ImGui::Text("%s: %.6g",key.c_str(),value.get<double>());
            if(result.contains("gain")) ImGui::Text("Heater gain %.6f W/K | Feedforward %.3f W",
                number(result,"gain"),number(result,"feedforward_w"));
        }
        ImGui::Checkbox("Contents mean (instead of shell +x)",&contents);
        ImGui::SameLine();ImGui::Checkbox("Power diagnostics",&details);
        ImGui::SetNextItemWidth(210);
        if(ImGui::Combo("Time range",&range,"Full experiment\0Warmup 0..1500 s\0Burst 1500..2400 s\0Calculated so far\0"))auto_fit=true;
        const float available=ImGui::GetContentRegionAvail().y;
        if(ImPlot::BeginPlot("Temperatures",ImVec2(-1,std::max(150.f,available*(details?.49f:.65f))))) {
            ImPlot::SetupAxes("Time, s","Temperature, C");
            if(auto_fit) {
                double lo=range==2?1500.:0., hi=range==1?1500.:range==2?2400.:
                    range==3?std::max(100.,t+50.):std::max(3000.,t);
                double ymin=missing,ymax=missing;
                const auto include=[&](const std::vector<double>& x,const Series& series,const std::string& key) {
                    const auto found=series.find(key);
                    if(found==series.end())return;
                    for(std::size_t j=0;j<std::min(x.size(),found->second.size());++j) {
                        const double y=found->second[j];
                        if(x[j]<lo || x[j]>hi || !std::isfinite(y))continue;
                        ymin=std::isfinite(ymin)?std::min(ymin,y):y;
                        ymax=std::isfinite(ymax)?std::max(ymax,y):y;
                    }
                };
                for(int i=0;i<9;++i)if(sensors[i])include(experiment.time,experiment.temperatures,"T"+std::to_string(i+1));
                for(int i=0;i<30;++i)if(cells[i]) {
                    char key[6];std::snprintf(key,sizeof key,"B%02d",i);
                    include(curves.time,contents?curves.contents:curves.shell,key);
                }
                ImPlot::SetupAxisLimits(ImAxis_X1,lo,hi,ImGuiCond_Always);
                if(std::isfinite(ymin) && std::isfinite(ymax)) {
                    const double pad=std::max(1.,.05*(ymax-ymin));
                    ImPlot::SetupAxisLimits(ImAxis_Y1,ymin-pad,ymax+pad,ImGuiCond_Always);
                }
            }
            for(int i=0;i<9;++i) if(sensors[i]) {
                auto key="T"+std::to_string(i+1);line("Experiment "+key,experiment.time,experiment.temperatures,key);
            }
            const auto& temperatures=contents?curves.contents:curves.shell;
            for(int i=0;i<30;++i) if(cells[i]) {
                char key[6];std::snprintf(key,sizeof key,"B%02d",i);
                line(std::string("Model ")+key+(contents?" contents":" shell"),curves.time,temperatures,key);
            }
            ImPlot::EndPlot();
        }
        if(ImPlot::BeginPlot("B10 shell minus T5 (proxy)",ImVec2(-1,std::max(100.f,available*.25f)))) {
            ImPlot::SetupAxes("Time, s","Error, K");
            if(auto_fit) {
                ImPlot::SetupAxisLimits(ImAxis_X1,0.,std::max(1500.,t),ImGuiCond_Always);
                double extent=1.;
                for(double e:error)if(std::isfinite(e))extent=std::max(extent,1.05*std::abs(e));
                ImPlot::SetupAxisLimits(ImAxis_Y1,-extent,extent,ImGuiCond_Always);
            }
            if(!error.empty())ImPlot::PlotLine("Shell - T5",curves.time.data(),error.data(),static_cast<int>(error.size()));
            ImPlot::EndPlot();
        }
        if(details && ImPlot::BeginPlot("Power",ImVec2(-1,std::max(100.f,available*.23f)))) {
            ImPlot::SetupAxes("Time, s","Power, W");
            if(auto_fit) {
                double peak=1.;
                for(const char* key:{"Heater W","R2 total W"}) {
                    const auto found=curves.diagnostics.find(key);
                    if(found!=curves.diagnostics.end())
                        for(double p:found->second)if(std::isfinite(p))peak=std::max(peak,p);
                }
                ImPlot::SetupAxisLimits(ImAxis_X1,0.,std::max(100.,t+50.),ImGuiCond_Always);
                ImPlot::SetupAxisLimits(ImAxis_Y1,0.,1.05*peak,ImGuiCond_Always);
            }
            line("Heater",curves.time,curves.diagnostics,"Heater W");
            line("R2 total",curves.time,curves.diagnostics,"R2 total W");
            ImPlot::EndPlot();
        }
        auto_fit=false;
        ImGui::End();ImGui::Render();
        int w,h;glfwGetFramebufferSize(window,&w,&h);glViewport(0,0,w,h);
        glClearColor(.08f,.09f,.11f,1);glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());glfwSwapBuffers(window);
    }
    ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();ImGui::DestroyContext();glfwDestroyWindow(window);glfwTerminate();
}
