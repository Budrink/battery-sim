#pragma once
struct ResponsePlot {
    const char* selector;
    const char* x_key;
    const char* measured_key;
    const char* predicted_key;
    const char* score_key;
    const char* score_unit;
    double score_scale;
    const char* title;
    const char* x_label;
    const char* y_label;
    const char* residual_label;
    double residual_scale;
    bool scatter;
};
static void response_panel(const Json& state,std::string& selected,bool& fit_axes,const ResponsePlot& plot) {
    const auto cases=state.value("cases",Json::array());
    if(cases.empty()){ImGui::TextUnformatted("Preparing calibration observations...");return;}
    const Json* chosen=nullptr;
    if(ImGui::BeginCombo(plot.selector,selected.c_str())) {
        for(const auto& c:cases) {
            const auto id=c["id"].get<std::string>();
            if(ImGui::Selectable(id.c_str(),id==selected)){selected=id;fit_axes=true;}
        }
        ImGui::EndCombo();
    }
    for(const auto& c:cases)if(c["id"]==selected)chosen=&c;
    if(!chosen){chosen=&cases[0];selected=(*chosen)["id"];fit_axes=true;}
    const auto& c=*chosen;
    ImGui::Text("%s | RMSE %.2f %s",c.value("split",std::string()).c_str(),
                plot.score_scale*c.value(plot.score_key,0.),plot.score_unit);
    const bool conditional=c.value("conditional_markers",false);
    if(c.contains("trend_scope"))ImGui::TextWrapped("%s",c["trend_scope"].get<std::string>().c_str());
    if(ImGui::Button("Reset plot ranges"))fit_axes=true;
    const auto x=values(c,plot.x_key),measured=values(c,plot.measured_key),predicted=values(c,plot.predicted_key);
    const float height=std::max(180.f,ImGui::GetContentRegionAvail().y*.68f);
    if(fit_axes)ImPlot::SetNextAxesToFit();
    if(ImPlot::BeginPlot(plot.title,ImVec2(-1,height))) {
        ImPlot::SetupAxes(plot.x_label,plot.y_label);
        trace("Experiment",x,measured,plot.scatter);
        trace(conditional?"Model at measured conditions":"Model",x,predicted,conditional);
        if(c.contains("trend_capacity_ah"))
            trace(c.value("trend_label",std::string("Standard-condition model")).c_str(),
                  values(c,"trend_days"),values(c,"trend_capacity_ah"));
        ImPlot::EndPlot();
    }
    Values error;
    for(size_t i=0;i<std::min(measured.size(),predicted.size());++i)
        error.push_back(plot.residual_scale*(predicted[i]-measured[i]));
    if(fit_axes)ImPlot::SetNextAxesToFit();
    if(ImPlot::BeginPlot("Residual",ImVec2(-1,-1))) {
        ImPlot::SetupAxes(plot.x_label,plot.residual_label);
        trace("Residual",x,error,conditional);ImPlot::EndPlot();
    }
    fit_axes=false;
}
