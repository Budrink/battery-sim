#pragma once
#include "response_panel.hpp"
static void electrical_panel(const Json& state,std::string& selected,bool& fit_axes) {
    const ResponsePlot plot{"Electrical test","time_s","measured_voltage_v","predicted_voltage_v",
        "voltage_rmse_v","mV",1000.,"Terminal voltage","Physical test time, s","Voltage, V",
        "Model - experiment, mV",1000.,false};
    response_panel(state,selected,fit_axes,plot);
}
static void cycle_aging_panel(const Json& state,std::string& selected,bool& fit_axes) {
    const std::string x_label=state.value("x_axis_label",std::string("Recorded drive cycles"));
    const ResponsePlot plot{"Physical cell","cycle_count","measured_capacity_ah","predicted_capacity_ah",
        "rmse_fraction","% of initial capacity",100.,"Discharge capacity",x_label.c_str(),"Capacity, Ah",
        "Model - experiment, mAh",1000.,true};
    response_panel(state,selected,fit_axes,plot);
}
static void calendar_capacity_panel(const Json& state,std::string& selected,bool& fit_axes) {
    const ResponsePlot plot{"Physical cell","days","measured_capacity_ah","predicted_capacity_ah",
        "rmse_fraction","% of initial capacity",100.,"Discharge capacity","Days since initial reference","Capacity, Ah",
        "Model - experiment, mAh",1000.,true};
    response_panel(state,selected,fit_axes,plot);
}
static void charge_balance_panel(const Json& state,std::string& selected,bool& fit_axes) {
    const ResponsePlot plot{"Physical cell","accepted_charge_ah","measured_loss_ah","predicted_loss_ah",
        "rmse_ah","Ah",1.,"Unreturned charge between reference checkups","Accepted positive charge, Ah","Charge deficit, Ah",
        "Model - experiment, Ah",1.,false};
    response_panel(state,selected,fit_axes,plot);
}
