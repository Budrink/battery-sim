#include <GLFW/glfw3.h>
#include <imgui.h>
#include <implot.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <cstdio>
using Json=nlohmann::json;
using Values=std::vector<double>;
static Values values(const Json& row,const char* key) {
    return row.contains(key)&&row[key].is_array()?row[key].get<Values>():Values{};
}
static void trace(const char* name,const Values& x,const Values& y,bool measured=false) {
    const int n=static_cast<int>(std::min(x.size(),y.size()));
    if(!n)return;
    if(measured)ImPlot::PlotScatter(name,x.data(),y.data(),n);
    else ImPlot::PlotLine(name,x.data(),y.data(),n);
}
#include "thermal_panel.hpp"
#include "electrical_panel.hpp"
int main(int argc,char**argv) {
    if(argc<2){std::fprintf(stderr,"Usage: %s RUN_DIRECTORY [--hidden] [--frames N]\n",argv[0]);return 2;}
    const auto folder=std::filesystem::absolute(argv[1]);
    bool hidden=false;int limit=0;
    for(int i=2;i<argc;++i){const std::string a=argv[i];if(a=="--hidden")hidden=true;
        else if(a=="--frames"&&i+1<argc)limit=std::stoi(argv[++i]);else return 2;}
    if(!glfwInit())return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    if(hidden)glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
    auto* window=glfwCreateWindow(1400,960,"BatterySim | Cell calibration monitor",nullptr,nullptr);
    if(!window){glfwTerminate();return 1;}
    glfwMakeContextCurrent(window);glfwSwapInterval(1);
    ImGui::CreateContext();ImPlot::CreateContext();ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename=nullptr;ImGui::GetIO().FontGlobalScale=1.2f;
    ImGui_ImplGlfw_InitForOpenGL(window,true);ImGui_ImplOpenGL3_Init("#version 330");
    Json state=Json::object();std::string selected="P043_1_S11_C04";
    bool by_charge=false,fit_axes=true;int frames=0;
    auto last=std::chrono::steady_clock::time_point{};
    while(!glfwWindowShouldClose(window)) {
        glfwWaitEventsTimeout(.1);
        const auto now=std::chrono::steady_clock::now();
        if(now-last>std::chrono::seconds(1)) {
            std::ifstream input(folder/"status.json");
            if(input){auto next=Json::parse(input,nullptr,false);if(next.is_object())state=std::move(next);}
            last=now;
        }
        ImGui_ImplOpenGL3_NewFrame();ImGui_ImplGlfw_NewFrame();ImGui::NewFrame();
        const auto* viewport=ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);ImGui::SetNextWindowSize(viewport->WorkSize);
        ImGui::Begin("HG2 calibration",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings);
        ImGui::Text("Run: %s",state.value("run",folder.filename().string()).c_str());
        ImGui::Text("%s | %s",state.value("status",std::string("waiting")).c_str(),state.value("stage",std::string("Waiting for calibration process")).c_str());
        const bool thermal=state.value("kind",std::string())=="thermal";
        if(!thermal)ImGui::Text("Start %d / %d | evaluations %d | wall %.1f s",state.value("start",0),state.value("starts",0),state.value("evaluations",0),state.value("wall_s",0.));
        ImGui::TextWrapped("%s",state.value("model",std::string("HG2 capacity and pulse resistance")).c_str());
        ImGui::Text("Holdout: %s",state.value("holdout",std::string("sealed")).c_str());
        if(state.contains("assessment"))ImGui::TextWrapped("%s",state["assessment"].get<std::string>().c_str());
        if(!thermal&&state.contains("scores"))for(const auto&[role,s]:state["scores"].items())
            ImGui::Text("%s: capacity RMSE %.2f%% | worst cell %.2f%% | resistance RMSE %.2f%%",role.c_str(),
                100*s.value("capacity_rmse_fraction",0.),100*s.value("maximum_cell_capacity_rmse_fraction",0.),100*s.value("resistance_rmse_fraction",0.));
        if(thermal)thermal_panel(state,selected,fit_axes);
        else if(state.value("kind",std::string())=="electrical")electrical_panel(state,selected,fit_axes);
        else if(state.value("kind",std::string())=="cycle_aging")cycle_aging_panel(state,selected,fit_axes);
        else if(state.value("kind",std::string())=="calendar_capacity")calendar_capacity_panel(state,selected,fit_axes);
        else if(state.value("kind",std::string())=="charge_balance")charge_balance_panel(state,selected,fit_axes);
        else {
        if(ImGui::CollapsingHeader("Candidate parameters / search history")) {
            if(state.contains("parameters"))ImGui::TextWrapped("%s",state["parameters"].dump(2).c_str());
            Values x,y;if(state.contains("history"))for(const auto&h:state["history"]){x.push_back(h["evaluation"]);y.push_back(100*h["score"].get<double>());}
            if(ImPlot::BeginPlot("Fit convergence",ImVec2(-1,150))){ImPlot::SetupAxes("Evaluation","Capacity RMSE, %");trace("Best fit",x,y);ImPlot::EndPlot();}
        }
        const auto cases=state.value("cases",Json::array());
        const Json* chosen=nullptr;
        if(!cases.empty()) {
            if(ImGui::BeginCombo("Cell",selected.c_str())) {
                for(const auto&c:cases){const auto id=c["id"].get<std::string>();const auto label=id+" / "+c["split"].get<std::string>();
                    if(ImGui::Selectable(label.c_str(),id==selected)){selected=id;fit_axes=true;}}
                ImGui::EndCombo();
            }
            for(const auto&c:cases)if(c["id"]==selected)chosen=&c;
            if(!chosen){chosen=&cases[0];selected=(*chosen)["id"];}
        }
        if(ImGui::Checkbox("Capacity X = positive nominal charges",&by_charge))fit_axes=true;
        ImGui::SameLine();if(ImGui::Button("Reset plot ranges"))fit_axes=true;
        if(chosen) {
            const auto&c=*chosen;const auto&cfg=c["configuration"];
            ImGui::Text("%s | bath %s C | charge/discharge %s / %s C | storage SOC %s%%",c["split"].get<std::string>().c_str(),
                cfg["age_temp"].get<std::string>().c_str(),cfg["age_chg_rate"].get<std::string>().c_str(),
                cfg["age_dischg_rate"].get<std::string>().c_str(),cfg["age_soc"].get<std::string>().c_str());
            const auto x=values(c,by_charge?"nominal_charges":"days");const auto px=values(c,"pulse_days");
            const char* x_label=by_charge?"Positive charge / original 3 Ah":"Days since first observed checkup";
            const float height=std::max(170.f,(ImGui::GetContentRegionAvail().y-28)/2);
            if(fit_axes)ImPlot::SetNextAxesToFit();
            if(ImPlot::BeginPlot("Capacity: experiment and model",ImVec2(-1,height))) {
                ImPlot::SetupAxes(x_label,"Capacity, Ah");trace("Measured discharge",x,values(c,"measured"),true);
                trace("Conditional capacity model",x,values(c,"predicted"));
                trace("Per-condition diagnostic (not common law)",x,values(c,"diagnostic_capacity"));ImPlot::EndPlot();
            }
            const float width=(ImGui::GetContentRegionAvail().x-12)/2;
            if(fit_axes)ImPlot::SetNextAxesToFit();
            if(ImPlot::BeginPlot("Capacity residual",ImVec2(width,height))) {
                ImPlot::SetupAxes(x_label,"Model - measured, Ah");trace("Residual",x,values(c,"error_ah"));ImPlot::EndPlot();
            }
            ImGui::SameLine();if(fit_axes)ImPlot::SetNextAxesToFit();
            if(ImPlot::BeginPlot("Resistance at RT / 50% SOC",ImVec2(-1,height))) {
                ImPlot::SetupAxes("Days since first observed checkup","Resistance, mOhm");
                trace("Measured 10 ms",px,values(c,"measured_mohm"),true);trace("Model",px,values(c,"predicted_mohm"));
                ImPlot::HideNextItem(true,ImGuiCond_Once);trace("1 s (polarization diagnostic)",px,values(c,"measured_1s_mohm"),true);
                ImPlot::EndPlot();
            }
            fit_axes=false;
        }
        }
        ImGui::End();ImGui::Render();int w,h;glfwGetFramebufferSize(window,&w,&h);glViewport(0,0,w,h);
        glClearColor(.08f,.09f,.11f,1);glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());glfwSwapBuffers(window);
        if(limit&&++frames>=limit)break;
    }
    ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();ImPlot::DestroyContext();ImGui::DestroyContext();
    glfwDestroyWindow(window);glfwTerminate();std::printf("HG2 monitor closed cleanly; loaded %zu cases\n",state.value("cases",Json::array()).size());
    return 0;
}
