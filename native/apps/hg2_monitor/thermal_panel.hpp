#pragma once
// Called after the common run/status header. Input temperatures are degrees C;
// native solver and fitting files use kelvin and convert only for presentation.
static void thermal_panel(const Json& state,std::string& selected,bool& fit_axes) {
    ImGui::TextWrapped("%s",state.value("thermal_description",std::string("Cylindrical contents + finite steel casing. Measured T is a surface observation; core T is calculated.")).c_str());
    if(state.contains("parameters") && state["parameters"].contains("bath_h_w_per_m2_k"))
        ImGui::Text("Bath h %.3f W/(m2 K) | measured fresh R %.3f mOhm",
                    state["parameters"]["bath_h_w_per_m2_k"].get<double>(),
                    1000*state["parameters"].value("resistance_ohm",0.));
    const auto cases=state.value("cases",Json::array());
    if(cases.empty()) {ImGui::TextUnformatted("Preparing physical thermal traces...");return;}
    const Json* chosen=nullptr;
    if(ImGui::BeginCombo("Thermal case",selected.c_str())) {
        for(const auto& c:cases) {
            const auto id=c["id"].get<std::string>();
            if(ImGui::Selectable(id.c_str(),id==selected)){selected=id;fit_axes=true;}
        }
        ImGui::EndCombo();
    }
    for(const auto& c:cases)if(c["id"]==selected)chosen=&c;
    if(!chosen){chosen=&cases[0];selected=(*chosen)["id"];}
    const auto& c=*chosen;
    ImGui::TextWrapped("%s",c.value("description",std::string()).c_str());
    if(ImGui::Button("Reset thermal plot ranges"))fit_axes=true;
    const auto times=values(c,"time_s");
    const float height=std::max(180.f,ImGui::GetContentRegionAvail().y*.68f);
    if(fit_axes)ImPlot::SetNextAxesToFit();
    if(ImPlot::BeginPlot(state.value("thermal_plot_title",std::string("HG2: contents, steel shell and bath")).c_str(),ImVec2(-1,height))) {
        ImPlot::SetupAxes("Elapsed physical time, s","Temperature, C");
        trace(state.value("measured_label",std::string("Measured surface NTC")).c_str(),times,values(c,"measured_c"),true);
        trace(state.value("sensor_label",std::string("Calculated sensor (KIT rule)")).c_str(),times,values(c,"predicted_c"));
        trace(state.value("core_label",std::string("Contents")).c_str(),times,values(c,"core_c"));
        trace("Steel side",times,values(c,"shell_side_c"));
        trace("Steel bottom",times,values(c,"shell_bottom_c"));
        trace(state.value("bath_label",std::string("Measured bath / prescribed qualification bath")).c_str(),times,values(c,"bath_c"));
        ImPlot::EndPlot();
    }
    if(fit_axes)ImPlot::SetNextAxesToFit();
    if(ImPlot::BeginPlot("Applied electrical current",ImVec2(-1,-1))) {
        ImPlot::SetupAxes("Elapsed physical time, s","Current, A");
        trace("Current",times,values(c,"current_a"));ImPlot::EndPlot();
    }
    fit_axes=false;
}
