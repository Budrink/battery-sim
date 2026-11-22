# Charge-induced R1 aging

The terminal-charge law below is common to cell models. Its coefficient and
original capacity belong to the material, not to the solver or fixture.
Repeated charging means accepted positive charge; this does **not** establish
an abuse law for overcharge beyond rated voltage/SOC.

`contents.conversion.charge_degradation_per_nominal_charge` is a dimensionless
hazard per original nominal **positive terminal charge**. Default: **0**.
The original capacity is `contents.electrical.nominal_capacity_coulomb` in C;
3 Ah corresponds to 10800 C. It is not the remaining capacity.

For healthy stock H = A + Bc, electric aging alone gives

    H(Q+) = H(0) exp(-epsilon Q+ / Qnom)
    dH/dt = -(k_R1(T) + epsilon max(I_actual, 0) / Qnom) H

A prescribed current is integrated over the positive part of each piecewise
linear interval, including zero crossings. Voltage-limited drive uses accepted
terminal charge, not requested current. Discharge and rest do not activate this
branch and never heal damage. Thermal R1 remains independent. The electric
hazard is not multiplied by the numerical runaway-power control or limited by
the thermal access timescale.

Electric R1 feeds the existing finite precursor/inert split, unlocks the existing
ISC stock and shares the same irreversible damage. It does not create another
energy reservoir, emit gas directly or produce a separate heat source. Existing
I²R, electrical-work, chemical and thermal ledgers account for subsequent charging,
R2 and ISC. No extra state fields/checkpoint trajectory version are required.

For example epsilon=1e-4 would consume 0.0099995% healthy stock per full positive
nominal charge. This is a numerical example, **not a fitted HG2 coefficient**.
No nonzero default is introduced. The selected FSRI059 fixtures remain fresh,
with no charge-throughput aging; their chemistry and user JSON are unchanged.

Implementation:

- `electrical/charge_aging.hpp`: terminal-throughput rate.
- `chemistry/material_inventory.hpp`: finite material stocks and exact R1/R2 transfer.
- `chemistry/internal_short.hpp`: access, hazard and discharge of stored charge.
- `chemistry/conversion.hpp`: R2 heat/gas closure and operator composition.

Calibration must distinguish calendar aging, charging throughput, temperature,
SOC window and charge/discharge rates. Capacity loss is an **observation proxy**,
not a direct measurement of the model's R1 precursor or thermal-runaway risk.
The first HG2 series prepares capacity and pulse-resistance observations; it
cannot by itself identify gas combustion, vent geometry or heat capacities.
This change is not a complete OCV/SOC or reversible external-discharge model.

## Model-specific empirical calibration

The selected first-pass LG INR18650HG2 parameters are frozen in
`examples/battery-models/lg-inr18650hg2-v1.json`. The file embeds the fitted
coefficients, thermal prior, SOC-dependent electrical/heat tables, source hashes
and applicability limits; loading coefficients does not require raw run files.
KIT oil-bath coefficients and sensor interpretation live separately in
`examples/calibration/hg2-kit-oil-fixture-v1.json`.

`scripts/battery_models/aging.py` contains the common mathematical response
functions. HG2 identification scripts now call these functions. In particular,
the cycling retention is

    C/C0 = exp[-epsilon*tau*log(1+N/tau) - (N/K)^p]
    N = Q_positive / Q_original_nominal

epsilon, tau, K and p depend on the chosen model and operating conditions.
HG2's stress transforms, fitted vectors and fitting bounds stay in the HG2
adapter/profile. They are not defaults for other battery models. Calendar
retention and resistance growth also use common functions with explicit
coefficients. Changing conditions accumulates hazard increments; it does not
restore lost capacity.

The selected cycle response already includes time-related effects. Do not add
the fitted calendar loss on top of it. Likewise, empirical lost capacity is not
automatically a measured R1 stock fraction. This profile is a user-selected
development baseline, not a promoted native chemistry or overcharge law.
The existing native positive-charge R1 mechanism remains shared and unchanged.

Next qualification: couple predicted capacity/resistance/SOC with electrical
work and shell/core heat in a full replay; check held-out HG2 traces and ledgers.
Then refine cold/WLTP regimes and the 10–25 C branch transition. A different
cell model or abuse/overcharge requires its own evidence and coefficients.

## Partially reversible damage research

The isolated NCR18650B research model in `scripts/battery_models/maturation.py`
uses accessible fraction A, labile damage L and persistent damage P:

    D = P + L; A = 1 - D
    G = (a / (D + d0) + b * D^2) * weighted_positive_charge_rate * A
    fixation = f * L / tau
    recovery = (1-f) * (1-P)^n * L / tau
    dP/dt = fixation
    dL/dt = G - fixation - recovery

All newly formed damage enters L. The split occurs during subsequent relaxation,
not at generation. P retains history: two cells with equal D can recover at
unequal rates. With n=0 and no load, L decays exponentially with time constant
tau, fraction f of that original L becomes persistent, and fraction 1-f recovers.
For n>0, accumulated persistent damage also inhibits recovery. The fixed exponent
is a tested model-family choice, not silently tuned on development cells.

P must be monotone; total D need not be. A+L+P=1 and nonnegative fractions are
checked without state clipping. Initial logged prehistory is propagated before
normalizing capacity to its first measured reference. The native thermal damage
law, chemical inventory, charge and energy balances are unchanged. Recovery of
this **capacity/accessibility proxy** must never restore consumed reactants or
already released energy.

Fit cells remain 2_117/2_079; 2_118/2_081 are previously exposed development
checks. Final validation cells remain closed. Paired RTP25 discharge differences
and input-selected rest intervals constrain recovery alongside the capacity
curve. These correlated residuals use engineering weights, not an independent
measurement likelihood. An endpoint accessibility proxy still differs from a
closed electrical discharge simulated to its voltage cutoff.

The optional `load_per_surviving` research variant divides the generation stress
by predicted `1-P`. This tests increased relative loading as persistent damage
accumulates. It never substitutes measured capacity into the state evolution;
it is a separate hypothesis, not a validated correction or a native default.
# Наблюдаемая ёмкость и электрическая отсечка

`scripts/battery_models/voltage_cutoff.py` — отдельный offline-оператор для
CC-разряда/заряда и отдыха. Он использует существующую пассивную электрическую
схему: `V=U(z)+I*R0(z)+sum(vp)`, `C*dv/dt=I-v/R`,
`dz/dt=I/(3600*Q)`; положительный ток заряжает. Измеренная отданная ёмкость
определяется интегралом тока до пересечения порога напряжения. Она не равна
автоматически полному запасу или доле неповреждённого вещества.

Вызывающая сторона передаёт Q и начальные состояния независимо от оцениваемой
ёмкости. Отдых сохраняет заряд; энергия RC рассеивается в резисторах.
Оператор возвращает отдельные события `voltage_cutoff`, `model_domain_boundary`
и `duration`; запрещено считать границу таблицы OCV доказательством разряда.
Поиск первого пересечения имеет явный шаг проверки `sample_s`, требующий
квалификации при новых параметрах; RC-состояния вычисляются аналитически.

Проверка `ncr_cutoff_response.py` на открытых NCR079/081 показала, что старый
fresh-профиль достигает конца своей эмпирической оси ёмкости при2.915V,
ещё до2.5V. Поэтому оператор пока не подключён как замена наблюдения в
lifetime optimizer: прежде нужно согласовать OCV/импеданс у отсечки.
Новые конститутивные коэффициенты и native-физика этой проверкой не вводятся.

## Аналитический потенциал и перенос заряда: исследовательский вариант

Следующий offline-этап находится в `charge_diffusion.py`. В нём Q — эффективный
запас в А·ч, f — доля поверхностного объёма, z — заполнение от0 до1,
I положителен при зарядке:

```text
d(z_mean)/dt = I / (3600 Q)
d(delta)/dt = I / (3600 Q f) - delta/tau
z_surface = z_mean + (1-f)*delta
z_bulk = z_mean - f*delta
U(z) = a + b*z + c*ln(z+eps) - d*ln(1-z+eps)
V = U(z_surface) + I*R0 + vp_fast
tau_fast*d(vp_fast)/dt = I*Rf - vp_fast
```

При b,c,d>0 потенциал монотонен; eps=1e-6 фиксировано. Взвешенное заполнение
f*z_surface+(1-f)*z_bulk равно z_mean. Отдых меняет распределение и напряжение,
но не интеграл заряда. Диффузионный поток
J=3600*Q*f*(1-f)*delta/tau даёт неотрицательное тепло
J*(U(z_surface)-U(z_bulk)); химическая энергия вычисляется интегрированием U
по заряду обоих объёмов. Энергия RC, I²R и работа клемм считаются отдельно.
Область0..1 обязательна, выход из неё не маскируется температурной или
зарядовой подпоркой. Модель — эффективная двухобъёмная аппроксимация;
связь поверхностного заполнения с потенциалом мотивирована диффузионными
[электродными моделями](https://docs.pybamm.org/en/v25.12.1/source/examples/notebooks/models/SPM.html),
но это не реализация и не идентификация полного SPM.

В `ncr_diffusion_fit.py` общая OCV определяется по свежим первым разрядам
fit-ячеек117/079. Далее Q/tau/R0 характеризуются по первому разряду каждого
checkup, второй используется для проверки. Начальное напряжение после отдыха
остаётся измеренной граничной величиной. Поэтому небольшая ошибка второго
разряда подтверждает условный электрический отклик, а не предсказание старения.
Исходная временная ось и токи сохранены. При сравнении waveform ток задан
измеренным протоколом; свободная отсечка2.5V оценивается отдельным CC-расчётом.

Рабочий допуск пользователя —0.1Ah. Отчёты показывают RMS, максимальную
ошибку и число отдельных превышений. В r5 электрического исследования
84/90 проверок ёмкости укладываются; шесть превышений относятся к079.
Профиль `panasonic-ncr18650b-charge-diffusion-research-v1.json` остаётся
кандидатом: Q упирается в верхнюю границу, часть коэффициентов слабо
идентифицируема. Нельзя трактовать fitted Q как прямое измерение химзапаса.

`ncr_diffusion_aging.py` отдельно проверяет прогноз полного входного прошлого
через maturation P/L и наблюдение Q=Q0*(1-P),
log(tau)=log(tau0)+kP*P+kL*L, log(R0)=log(R00)+kR*(P+L).
Опциональное начальное tau/R каждой ячейки — дополнительная условная
характеризация, не использование её последующих потерь. Три проверенные
семьи не прошли перенос на081; поздние development результаты не выбирают
семью вместо удержанного training forecast. Все final-ячейки остаются закрыты.

`ncr_diffusion_qualification.py` проверяет независимый ODE, отсечку и энергию
при фиксированных параметрах checkup. `ncr_diffusion_aging_qualification.py`
проверяет ODE состояний и сгущение входной истории для связи со старением.
Они не квалифицируют энергию непрерывного lifetime расчёта с меняющимся Q
и не заменяют native/CUDA replay. Ни один из этих новых законов не установлен
в рабочую FSRI-физику.

### Температура проверочного разряда и немонотонная ёмкость

Название RTP25 не означает изотермический разряд при25C. В открытых историях
117/118 измеренный температурный канал заметно меняется между checkup:
часть восстановлений ёмкости совпадает с более тёплым разрядом. Совпадение
не доказывает, что всё восстановление температурное. Его надо отделять от
P/L-состояний, прежде чем приписывать скачки обратимому повреждению.

Исследовательский `--thermal-transport` добавляет
`log(tau) += theta_tau*(298.15/T-1-x_ref)` и аналогичный член для R0,
где T вK, theta=Ea/(R*298.15), оба коэффициента неотрицательны.
Начальные эффективные tau/R каждой ячейки сначала приводятся к той же
обратной температуре: иначе их температурное различие ошибочно усиливало
бы скорость старения через initial-transport multiplier. Само Q не получает
температурной прибавки; заряд при отдыхе не возникает.

Сейчас используется измеренная медиана температуры данного разряда.
Точное место датчика не подтверждено publisher PDF: описана камера с
принудительным воздушным охлаждением, T таблицы load profiles относится
к камере. Нельзя автоматически считать канал температурой оболочки или
внутренностей. Например, на раннем checkup118 он почти не растёт при
разряде, хотя у117 наблюдается заметный нагрев. Эта точка не исключена.
Это **условная проверка электрического наблюдения**, не замена тепловой
модели цилиндра и не свободный прогноз температуры: медиана вычислена на
фактически наблюдавшемся интервале до экспериментального выключения.
Нельзя представлять её как заранее известный вход будущего свободного разряда.
Сохранённые NCR shell-response/initial-RTP35/45 profiles относятся к другой
эмпирической OCV/RC-схеме и разным source settings; их параметры RC не равны
новой диффузионной tau и не переносятся в неё без проверки.

`--cutoff-fit` использует ёмкость первого разряда до2.5V, а `--shape-fit`
дополнительно сравнивает её изменения между соседними checkup. Это
коррелированные инженерные критерии формы и уровня, а не дополнительные
независимые измерения. Вторые разряды по-прежнему исключены из objective.
В расширенной серии fit117/079/081, check118; роль081 изменена явно относительно
локальной предыдущей серии, исходно081 была fit в общем dataset split.
Закрытый финальный резерв не открыт. Низкий RMS не заменяет проверки
падения, восстановления и следующего падения.

Необязательная `generation_power` заменяет только положительную обратную
связь `b*D^2` на `b*D^n`, n>=1. По умолчанию n=2 и прежняя динамика сохранена.
Эта отдельная проверенная численно гипотеза не объясняет автоматически
восстановление ёмкости и не стала новым физическим default.

Опциональный `--thermal-additive` использует сумму свежего температурного
отклика и неотрицательной возрастной добавки:
`tau=tau_ref_cell*[exp(theta_tau*x)+expm1(kP*P+kL*L)]`,
аналогично для R с `kR*(P+L)`. При опорной температуре сохраняется прежнее
возрастное наблюдение. Это гипотеза для узкого диапазона измеренных RTP25
температур, а не идентификация отдельных микроскопических сопротивлений.

Если найденное время восстановления сравнимо с интервалом усреднения
нагрузки, надо уточнять **входную историю**, даже когда ODE решён точно.
Для tau=.02day старые45min оказались недостаточны: уточнение до минут
меняет позднюю ёмкость079 на~.076Ah без изменения параметров. Подготовка
`repeat_access_data --sparse` сохраняет те же счётчики, физические времена,
границы разрядов и моменты напряжения в CSR вместо плотных матриц.
`ncr_diffusion_aging --inputs` фиксирует конкретную историю и её manifest SHA.
Qualification сравнивает два разрешения для обоих разрядов; допустимое
численное отличие .001Ah существенно меньше пользовательских .1Ah.
Режим `--reference-mode sampled` явно ограничен локальными независимыми
ODE-проверками, дополненными полным replay с ужесточённым solver tolerance;
он не называется полным независимым ODE replay. Полный coarse replay
остаётся отдельным свидетельством. Ни один из этих тестов не заменяет CUDA.

### Запуск сохранённой модели без подбора

`diffusion_aging_observation.py` содержит общее преобразование состояний
P/L в Q/tau/R; подбор, численная проверка и независимый запуск используют
одни формулы. `diffusion_aging_model.FrozenDiffusionAging` принимает
замороженные коэффициенты и предоставляет два отдельных действия:
`history(...)` интегрирует исходную историю нагрузки от свежего состояния,
`discharge(...)` рассчитывает отдаваемую ёмкость до отсечки. Входные массивы
не меняются. Восстановление L не возвращает заряд или необратимый запас Q.

Пример воспроизведения сохранённого исследовательского профиля:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=scripts python3 -m battery_models.ncr_diffusion_replay \
  examples/battery-models/panasonic-ncr18650b-diffusion-aging-research-v2.json \
  data/development/ncr-saved-model-replay \
  --characterization data/calibration/model-ncr-charge-diffusion-20261120-r5/conditional-parameters.json \
  --monitor
```

Папка результата должна быть новой. Необязательное `--cells 2_117` выбирает
одну из уже открытых development-ячеек. Финальные закрытые ячейки этот
интерфейс не открывает. `--monitor` подключает результат к существующему
монитору электрической калибровки; без него текущий показ не переключается.
Из characterization используются только начальные tau/R, последующие
значения не входят в прогноз. Полные пути и SHA входов записываются в plan.
Повтор по другим входам помечается `same_qualified_inputs=false` и требует
своей проверки. Это воспроизводимый условный расчёт по измеренным нагрузке,
начальному напряжению и температуре разряда, а не автономный lifetime solver.

Гипотеза `--shared-damage-transport` отделяет разброс свежих ячеек от
возрастной добавки: `tau=tau0*(initial_ratio*exp(theta*x)+expm1(kP*P+kL*L))`,
аналогично для R. Дополнительных коэффициентов относительно additive
варианта нет. Начальный транспорт характеризуется прежним способом;
проверка этой гипотезы не меняет старые профили и не устанавливает её в FSRI.

Проверенный новый профиль экспортируется отдельно, без смены native default:

```sh
PYTHONPATH=scripts python3 -m battery_models.ncr_diffusion_profile \
  data/calibration/ИМЯ_ПОДБОРА \
  data/development/ИМЯ_ЧИСЛЕННОЙ_ПРОВЕРКИ \
  examples/battery-models/НОВЫЙ_ПРОФИЛЬ.json
```

Экспорт проверяет идентичность коэффициентов и входной истории с численной
проверкой; в профиль попадают превышения допуска и результат временного
прогноза. Статус остаётся candidate: точность численного интегрирования
не доказывает перенос экспериментального закона на другие ячейки.

### Проверка переноса замороженной NCR-модели

`ncr_frozen_campaign` проверяет все локальные незапечатанные физические
ячейки NCR из опубликованного split. Общие коэффициенты старения и цепи
не подбираются. `ncr_initial_characterization` выделяет прежний метод
начальной характеристики Q/tau/R: используется только первый разряд первой
проверки, в историю переносятся лишь tau/R. Последующие измерения ёмкости
используются для оценки ошибки, а не изменения коэффициентов.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=scripts python3 -m battery_models.ncr_frozen_campaign \
  examples/battery-models/panasonic-ncr18650b-diffusion-aging-research-v2.json \
  data/development/ncr-frozen-transfer-NEW
```

По умолчанию подключается существующий монитор; `--no-monitor` сохраняет
текущий показ. `--cells` ограничивает список только доступными незакрытыми
ячейками. Папка должна быть новой. Сохраняются исходные SHA, снимки кода,
характеристика начального состояния, история нагрузки, отказы и оба
проверочных разряда. В основной метрике используются вторые разряды,
первые поздние разряды оцениваются отдельно. Неполные и не прошедшие
проверку истории не исчезают из знаменателя количества ячеек.

Номинальные условия режима не нужны для расчёта по фактической нагрузке.
Поэтому отдельный режим адаптера `observed_history_only` допускает смену
протоколов и сохраняет неизвестные номинальные условия явно как неизвестные.
Он не разрешает нарушения исходного времени, счётчиков или доступа к final.
Обычные подборы по номинальным режимам по-прежнему требуют известного
единственного протокола. Исходная температура разряда остаётся условием
расчёта; это не самостоятельный тепловой прогноз.
Ошибка выделения ёмкости из неоцениваемого RTP05/15/35/45 записывается
отдельно и не удаляет измеренную нагрузку этого участка. Для RTP25
требования к наблюдениям остаются строгими; проверка исходной хронологии
и согласованности счётчиков действует для всей истории.

`--voltage-lower-v`/`--voltage-upper-v` расширяют только сетку входной
гистограммы. Редкие выходящие за сетку отсчёты сохраняются вместе с их
зарядом, а не обрезаются или удаляются. Такие повторы хранятся отдельно и
проверяются на контрольной ячейке. Несогласованную хронологию не исправляют
сдвигом времени или заряда.

`ncr_transfer_assessment` объединяет основной результат и явные повторы:
проверяет совпадение профиля и вычислительного ядра, сохраняет историю
каждого отказа и отдельно считает результат новых ячеек. Различающиеся
версии адаптеров записываются в доказательства. `ncr_transfer_refinement`
сравнивает 60/30-секундную историю на выбранных ячейках без изменения
коэффициентов; ужесточение ODE tolerance само по себе эту проверку не
заменяет. `ncr_transfer_plot` сохраняет ошибки по режимам и примеры полного
хода ёмкости в PNG/PDF. Эти инструменты не устанавливают модель в CUDA.

### Календарная и температурная ветвь NCR (исследовательский кандидат)

`thermal_maturation` расширяет тот же баланс A/L/P. Поток A→L получает
добавку от времени хранения, напряжения и измеренной температуры. Зарядовая
ветвь учитывает положительный заряд и накопленный заряд после последнего
разряда: это причинная характеристика глубины зарядного участка, а не
таблица коэффициентов по названиям опытов. Нормировка на3.25Ah — номинальная
координата нагрузки; она не утверждает текущую химическую ёмкость.

`ncr_thermal_inputs` сохраняет пропуски температурных измерений и допущения
о границах между файлами. `ncr_charge_excursions` сжимает совместную историю
напряжения, температуры и глубины участка, сохраняя зарядовый баланс.
`ncr_thermal_refinement` сравнивает подробный и укрупнённый вход с одинаковыми
замороженными коэффициентами, отдельно от допуска интегратора.

В `ncr_thermal_fit` первые разряды выбранных publisher-fit ячеек входят в
подбор; вторые разряды и другие физические ячейки служат проверкой. Final
остаются закрытыми. Условные Q/tau/R из первых CC/rest измерений помогают
разделять механизмы потери ёмкости, но не являются прямыми измерениями Q.
Предсказанная ёмкость определяется собственной отсечкой напряжения модели.
Продолжение навязанного тока до экспериментальной отсечки — другая граница;
его полный CC/rest-аудит сохраняется отдельно. `--voltage-precutoff` задаёт
фиксированные исходные отсчёты10–90% измеренного CC, не маску по предсказанию.

Производные подбора имеют абсолютный нижний шаг в координатах параметров
(`bounded_difference`), чтобы околонулевые коэффициенты не залипали из-за
погрешности интегратора. Это численный параметр подбора, не поправка физики.
Новый закон остаётся offline-кандидатом до проверки переноса. Native/CUDA,
FSRI и исходный профиль v2 этим поиском не заменяются.

Календарная обратная связь и циклическая могут различаться:

    D = P + L; S = P + w*L
    G = [(a/(D+d0) + b*S²)*qdot
         + calendar_rate*(1/(D+d0) + k*b/a*S²)]*(1-D)

Здесь qdot — взвешенный положительный заряд в тысячах номинальных циклов/сутки,
calendar_rate — коэффициент в1/сутки с температурной и потенциальной
зависимостью. k=1 восстанавливает прежнее равенство обратных связей; w=1
восстанавливает одинаковый вклад P/L. Эти ограничения проверяются отдельными
подборами и не объявляются физическими тождествами. Численные регрессии
проверяют оба предела и независимое решение Radau. Включение свободного w
в r15 не улучшило контроль r16 заметно; пока сохраняется w=1.

Фиксация и восстановление остаются положительными потоками L→P и L→A.
Температурный множитель меняет скорость фиксации: f — доля только при
опорной температуре, а не вероятность, которую умножают без ограничения.
Никакая восстановившаяся доля не возвращает уже потраченный заряд.
Флаг `--fit-thermal-observation` разрешает повторно оценить два прежних
температурных коэффициента электрического наблюдения, сохранив их как seed.
Он не подбирает температуру опыта и не меняет теплообмен стенда.

`ncr_thermal_profile` экспортирует отдельный профиль только после совпадения
коэффициентов в поиске, численной проверке и замороженном переносе. Профиль
содержит порядок параметров, ошибки вторых разрядов, ограничения применимости
и hashes доказательств. Даже прошедший численные проверки профиль остаётся
candidate, пока экспериментальный перенос не принят.

Численный допуск экспорта задаётся явно через
`--forcing-error-budget-ah` и записывается вместе с фактической максимальной
ошибкой сетки. Старое значение по умолчанию — 0,005 А·ч; для текущей серии
NCR используется явно объявленный экран 0,1 А·ч согласно уточнению
пользователя. Этот экран не заменяет экспериментальную ошибку и не ослабляет
проверку баланса запасов, монотонности необратимой части или событий отсечки.
В экспорт включаются ошибки каждой ячейки: среднее по всей серии не должно
скрывать отдельные неудачные режимы. Экспорт не устанавливает закон в native.

### Динамическое электрическое наблюдение NCR (offline)

`thermal_charge_diffusion` рассчитывает пассивный граф трёх зарядовых
объёмов с двумя временами переноса. Доли объёмов суммируются в единицу;
взвешенный заряд изменяется только интегралом измеренного терминального
тока. На шаге с замороженной средней температурой линейный ток интегрируется
аналитически. Температурный канал здесь измеренный: это не самостоятельный
прогноз нагрева оболочки или внутренностей.

Начальные параметры определяются одним Q и одной парой tau/R при 25 °C
для всего исходного температурного блока. При старении применяется
аддитивное разделение:

    tau(T) = tau_fresh,25 * exp(theta_tau*(298.15/T-1)) + tau_age
    R(T)   = R_fresh,25   * exp(theta_R*(298.15/T-1))   + R_age

Накопленная добавка не получает автоматически температурную зависимость
свежего материала. `dynamic_aging_observation` связывает эти добавки с
общими P/L; в исходном варианте Q уменьшается только с P и не возвращается
при восстановлении L. Проверяемое расширение доступности ёмкости описано ниже. Нормировки начальных параметров закреплены, добавление
новых ячеек не меняет предсказания уже рассмотренных.

Ёмкость определяется собственной отсечкой напряжения. Если модель продолжает
разряд после экспериментального завершения CC, явно продолжаются последний
CC-ток и температура; последующее экспериментальное охлаждение отдыха
не подставляется в ещё идущий модельный разряд. Эта экстраполированная часть
помечается в результатах. Полный принудительный CC/rest replay — другая
граница, его ошибки напряжения сохраняются отдельно.

Первый разряд может характеризовать промежуточные Q/tau/R; второй проверяет
их без переподбора. Такая проверка не равна предсказанию срока службы.
`--coordinate-objective` ускоряет поиск общего закона по этим промежуточным
наблюдениям; `--linearized-cutoff` добавляет локальный отклик собственной
отсечки. Ни одна из этих аппроксимаций не используется для итоговых метрик:
после замораживания обязательны полная отсечка, уточнение входов и проверка
других физических ячеек. График химического запаса не выдаётся за доступную
ёмкость. Все final-ячейки остаются закрытыми.

`rest_charge_boundary` — отдельная диагностика распределения заряда по
напряжению предыдущего отдыха. Она не использует последующий разряд и
не подключена к общему закону по умолчанию. При коротком отдыхе медленная
мода плохо идентифицируется; её оценку нельзя трактовать как измеренный
внутренний профиль заряда.

### Проверяемые расширения общего закона (не установлены в native)

Две температурные ветви расходуют один запас доступного материала. Их
совместный множитель равен `(exp(theta_warm*x)+w*exp(-theta_cold*x))/(1+w)`,
где `x=1-298.15/T`. Холодная ветвь — проверяемая эффективная зависимость;
данные пока не доказывают конкретную микроскопическую реакцию.

Опциональная зависимость потерь на единицу заряда от тока:
`((1+abs(I_measured)/3.25 A)/1.5)^gamma`. Нормировка соответствует 0.5C,
при нулевом токе множитель конечен, gamma=0 отключает расширение. Весом
остаётся исходное положительное приращение измеренного счётчика заряда.
Четырёхмерная квадратура хранит совместные моменты напряжения, уже пройденной
глубины зарядки, температуры и тока. Старые трёхмерные данные нельзя незаметно
использовать с этим расширением: расчёт откажет. Идентификатор ячейки,
будущая ёмкость и номер протокола в генерацию повреждений не входят.

Локальное приближение отсечки применяется только для поиска. Режим
`--cutoff-center-seed` пересчитывает его около физической траектории начального
кандидата; промежуточные экспериментальные координаты не меняются. Это не
разрешает принимать приближённый score вместо точного replay. На прежнем
далёком центре обнаружено расхождение до 0.152 Ah, превышающее целевой допуск.

Дополнительно проверяется `Q_available = Qfresh_scale*(1-P-kappa*L)`,
`0<=kappa<=1`. При kappa=0 точно получается прежнее наблюдение. При kappa=1
всё лабильное повреждение временно блокирует доступную активную ёмкость.
Восстановление повышает ёмкость следующей зарядки, но не возвращает уже
израсходованный электрический заряд. Это пока модель полностью заряженных
reference-разрядов. Перенос в непрерывный native-цикл требует отдельного
согласования с текущим зарядом и энергией; такое внедрение не выполнено.

Календарное воздействие нельзя интегрировать экспонентой от среднего
напряжения целого цикла, даже с поправкой по дисперсии: при больших beta
это дало около 7% ошибки воздействия и до 0.28 Ah зависимости результата
от сетки. `ncr_calendar_quadrature` разбивает исходные длительности по
границам расчётных интервалов и узким совместным V/T bins. Та же квадратура
интегрирует температурную/потенциальную скорость фиксации. Она сохраняет
исходное right-endpoint правило и ранее объявленные границы пробелов данных.
Новые подборы используют `--calendar-quadrature`; legacy moments остаются
только для воспроизведения прежних результатов. Профиль с новой квадратурой
отказывается считать без соответствующих измеренных входов.

Для общего температурного множителя восстановления используется отдельный
флаг `thermal_recovery`: температурные часы fixation/recovery одинаковы,
дополнительного коэффициента нет. Сочетание с voltage-fixation или
committed-precursor пока явно запрещено, а не молча переинтерпретировано.
Флаг профиля обязан совпадать с выбранным решателем.

Для дальнейшего поиска используется `--chain-cutoff`: residual и best
определяются настоящей отсечкой каждого первого разряда. При вычислении
Якобиана заново строятся чувствительности отсечки по Q/logtau/logR в текущей
точке; они связываются с производными возрастных координат. Локальная модель
не выбирает лучший кандидат и не принимает шаг. Этот режим несовместим с
`--coordinate-objective`/`--linearized-cutoff`. Старые приближённые запуски
сохраняются как диагностические; их score не заменяет точный replay.

Опциональный `--feedback-power` заменяет фиксированную квадратичную обратную
связь общей степенью `(P+wL)^m`, `1<=m<=6` в поиске. Это один показатель
для всех режимов, не поправка отдельной ячейки. При m=2 получается прежний
закон, включая численную траекторию. Доступен только для двух запасов P/L;
расширение не меняет их баланс и пока требует собственной квалификации.

У stationary point forward-разности1e-4 дали до2.7% ошибки общего Якобиана
и неверный знак малой производной стоимости. Текущий chain-cutoff использует
central/one-sided second-order разности координат1e-5 и положительную
second-order электрическую касательную1e-4. Положительное направление
сохраняет нижнюю границу fresh transport. Проверка всего objective на
31fit-ячейке (три чувствительных коэффициента) дала ошибку менее0.082%.

`age_transport_law=depletion` — опциональная гипотеза нелинейного возрастного
переноса: прежний линейный age excess делится на A=1-P-L. Новых коэффициентов
нет; fresh transport и Q не меняются. Уменьшение A усиливает влияние тех же
повреждений на tau/R и восстановление после отдыха. Это эффективная
связность, не измеренная пористость. При A<=0 расчёт явно отказывает: такой
предел требует отдельного depleted event, а не скрытого epsilon. Native
вариант не установлен; сравнение с linear обязательно на тех же историях.

`--jacobian-workers 2` допускает только два fork-процесса для независимых
столбцов производной (OPENBLAS_NUM_THREADS=1). Рабочие процессы наследуют
входные массивы; их caches изолированы, записи objective/GUI/best остаются
в родительском процессе. Порядок столбцов и формулы не меняются. Реальная
матрица на refined048 совпала с serial побитово; workers>2 не разрешены.

Разбиение NCR задаётся нашим repository split, не авторами исходного набора.
Провал исходных fit-файлов может оставить протокол без обучающих наблюдений.
Тогда допустим только отдельный `--fit-extension-plan`: неизменный base split
с SHA256, явные added_fit_cells, причины и retained_development_cells. Final
никогда не допускается. Такое расширение после просмотра development
ошибок явно маркируется; его нельзя выдавать за независимую validation.
План20261121 добавляет076 для L223 (исходные078/132 не пригодны по часам),
оставляя130 для проверки и все37final закрытыми.

`--initial-reference-boundary` согласует условную lifetime-модель с измеренным
начальным Q/tau/R: P=L=0 задаётся на точном первом reference edge, а не до
предшествующей измерению подготовки. Это дополнительные повреждения
относительно известного начального состояния; модель не заявляет предсказание
формирования virgin cell. Исходное время не меняется. p6=reference_capacity_ah
фиксируется, поэтому оптимизатор не переопределяет измеренную начальную ёмкость
ради поздних точек. Legacy поведение сохраняется без флага; смешение профиля
и решателя с разными начальными границами явно запрещено.


Optional offline load-transient hypothesis (`--pulse-exposure`): a measured-current
filter with the independently frozen fresh reference time constant obeys
`tau dz/dt = I-z`. Exact held-current exposure `integral (I-z)^2 dt` is normalized
by `3600*3.25*3250` and multiplied by a single common positive weight (parameter32).
It uses the existing cycling V/T response and enters the existing finite A->L
stock. It is not added heat, a new damage reservoir, or a protocol-specific fit.
Initial filter state is relaxed; explicitly unlogged gaps assume zero current.
No microstructural interpretation is established. Missing/mismatched pulse inputs
are errors. Old profiles retain their old forcing. Research candidates require
numerical refinement and frozen transfer assessment, not just a training score.


The optional `pulse_charge_depth` hypothesis reuses the existing charge-excursion
exponent on a strictly causal feature: completed previous charge is held during
a discharge pulse train, zero-current pauses retain phase, and the next charging
phase starts new progress. No future half-cycle size is consulted. The additional
joint forcing coordinate is log(depth/3.25Ah). Unsupported/zero depth contributes
no transient-damage proxy and is separately reported; it does not remove measured
charge, chemistry, or thermal energy. `pulse_potential=fresh-ohmic` removes only
independently characterized signed series IR; it is not a full electrode-potential
reconstruction. These are offline candidate hypotheses, not native defaults.


The optional `pulse_discharge_loaded` candidate restricts only the additional
load-transient generation to measured negative current below -0.01A. The filter
memory still evolves through charging, rest, and declared gaps. Calendar aging,
fixation, and recovery continue normally. Its fourth joint coordinate reuses
the existing current-response exponent p29; no second pulse-rate coefficient
is introduced. Input preparation reports included, non-discharge, unknown-depth,
and subnormal exposure separately and checks their sum against the raw proxy.
This candidate has not been accepted as a universal material law. Source bytes
are frozen when preparation starts, and mixed-version output folders are refused.


`--separate-cold-current` tests independent common rate powers for the warm and
cold positive-charge branches. Parameter29 retains the warm response;
parameter33 is the nonnegative cold exponent in the fit. Both multiply the
same existing regularized rate coordinate and enter the same finite stocks.
The unused pulse slot32 must be exactly zero when pulse forcing is absent;
archived pulse coefficients cannot be silently reinterpreted. Equal rate powers
recover the old calculation exactly. This is an offline phenomenological
hypothesis, not a uniquely identified plating law or a new heat source.

Offline forcing can explicitly use `fresh-ohmic` potential: measured terminal
voltage minus signed `I * R_fresh(T)`, with the same independently characterized
fresh resistance as the electrical circuit. This is a research comparison, not
an OCV estimate or complete electrode-polarization correction. Charge/calendar
inputs must both declare the same potential and frozen electrical identity;
old inputs default to terminal voltage. Unobserved gaps retain the declared
zero-current boundary. No charge, heat, time axis or damage inventory is changed.
The correction has no fitted coefficient and is not an accepted default.

The optional offline `recombination_complement` hypothesis uses fixation
fraction `F=f+(1-f)*(1-(1-P)^n)` and recovery fraction `(1-f)*(1-P)^n`.
Both retain their explicitly selected temperature clocks. At a common clock,
L turnover keeps its time constant as the fraction of irreversible outcomes
increases with accumulated P. The original coefficients and finite A/L/P
stocks are reused; `n=0` reproduces the original law exactly. This is being
calibrated, not a validated native material law. The original slower-turnover
alternative remains available and its profiles retain their original meaning.

`independent_recovery_activation` gives L->A a separate shared Arrhenius
coordinate (parameter34). The measured duration quadrature supplies
`exp(theta_recovery*(1-298.15/T))`, independently of the fixation clock.
Zero activation recovers temperature-independent recovery; equality with the
fixation activation recovers the common-clock hypothesis. This adds one kinetic
coefficient, no new stock or energy source. Pulse and cold-current slots retain
their previous meanings; inactive slots must be zero. This branch is under
mechanism screening and must pass fresh broad calibration and numerical replay.

### Research observation: thermal activation of aging transport

The frozen electrical profile may explicitly set `age_temperature_law` to
`shared`. Then the existing fresh-fit Arrhenius coefficients act on the total
25°C diffusion time and resistance, including their nonnegative aging excess.
This changes the observation law without creating charge or modifying aging
stocks. Absent this field, archived candidates retain `fresh-only` activation.
Fresh cells and all transport at25°C are identical in both modes. Conditional
Q/transport targets must be regenerated for the selected law; the common fit
checks each target producer's plan, including merged symlink collections.
The new mode remains a research candidate until common-lifetime and numerical
qualification pass. Conditional per-reference fits alone are insufficient.

### Direct voltage constraints for the dynamic observer

`--dynamic-voltage` adds first-repeat measured CC/rest voltage residuals to the
true own-cutoff objective. It requires `--chain-cutoff` and rejects simultaneous
conditional-coordinate targets or the older constant-temperature voltage path.
The voltage scale is an explicit objective weight, not a voltage or temperature
rescaling. The forced experimental current history is a conditional diagnostic;
its post-model-cutoff state is never exported as the physical free trajectory.
Finite-stock violations in that diagnostic are penalized. Second repeats and
other physical cells do not enter the fit. Variable-length residual tangents
are used only for derivatives; every trial uses the actual observation solver.


### Версия наблюдения own-cutoff (исследовательская r38)

`--dynamic-voltage-boundary own-cutoff` воспроизводит CC до собственного
2.5V cutoff, затем нулевой ток с сохранением зарядовых мод и поляризации.
Измеренные часы не выравниваются по событию. Температура остаётся условной
границей: последнее CC значение после окончания измеренного CC, затем
измеренная T исходного времени при model rest. Это не тепловой прогноз.
Voltage objective сравнивает средние кривых в фиксированных интервалах вокруг
исходных отсчётов; точечное сравнение разрывно по положению switch. Интеграл
считает разность кривых до суммирования, чтобы избежать cancellation.
Raw instantaneous audit и прежний forced-source diagnostic сохраняются
отдельно. Последний не является физическим прогнозом за собственной отсечкой.
Граница явно записывается в profile/plan; старые записи сохраняют forced-source.
R38 остаётся кандидатом до численной и экспериментальной проверки.

R39 уточняет интегрирование V(t) возле включения и отключения тока шагом0.1s.
Observation bins остаются фиксированными, но соседние интервалы короче1s
объединяются: субсекундное положение контактора не является целью старения.
На8firstrefs сгущение исходной сетки до4x меняет criterion максимум на2.2mV
и cutoff capacity на0.000006Ah. Это численная, не экспериментальная проверка.


`own-cutoff-overlap` (r41 research) сохраняет ту же физическую trajectory.
Voltage loss интегрируется только по общим CC/rest участкам фиксированных
часов. Own-cutoff capacity loss сохраняет ошибку события во всех наблюдениях.
Полный instantaneous/full-bin audit, overlap-bin audit и coverage fractions
пишутся отдельно. Режим нужен, чтобы не оценивать импеданс из напряжений
при различном запрошенном токе; он не разрешает объявлять несошедшийся cutoff
совпавшим. R40 перенёсся на30other с RMSE0.209Ah — calibration ещё не принята.


### Optimization is not experimental convergence

The offline fitter supports `--optimizer scaled-lbfgsb` for the exact
own-cutoff objective. Search coordinates use fixed inverse initial Jacobian
column norms; bounded L-BFGS-B evaluates actual model residuals at every trial.
Only declared unsupported transport states are rejected; other failures
propagate. This changes search, not the constitutive law or physical bounds.
The optimizer report records its method, gradient optimality, active bounds
and loss. Its `success` field never implies a capacity tolerance pass.

R41 stopped on relative loss change with optimality5092.68. Independent
full-objective evaluations still found descent (cost309.723419 to306.447928
by p11+1), motivating r42. R42 retains the complete learned seed, all32fit
histories and held-out split. Numerical and frozen transfer checks remain
mandatory. The archived r42 helper has gtol1e-5; the subsequent helper tightens
this to1e-8 after a coupled analytical regression exposed a small stopping
error. Source snapshots distinguish these versions; no finished run is relabeled.


`--optimizer whitened-slsqp` additionally rotates the normalized Jacobian
with SVD. Singular-value amplification is capped at a1e-3 relative floor;
this is a search metric, not model regularization. Original parameter bounds
are imposed as linear constraints in the rotated coordinates. Objective and
Jacobian calls are separate, so rejected line-search points require only an
actual trajectory evaluation. Parameter-bound rounding within1e-10 relative
slack is corrected in search coordinates only; simulated states are never
clipped. The reported gradient is explicitly unprojected, not a KKT residual.
R43 carries the preserved r42 best; physical laws and objective remain fixed.


The offline `bounded-gn` search computes each damped Gauss-Newton step with
bounds in the original material-parameter coordinates. It accepts the step
only after actual-residual backtracking; damping is not a data penalty.
Numerically unresolved thermal proposals (attempt budget or step underflow)
are explicitly rejected, with the attempted parameters saved. They are not
clamped physical states and receive no invented score. Unexpected errors and
unresolved derivative probes remain fatal. A small objective change alone is
not convergence; the reported gradient is projected at active bounds.

`--calendar-voltage-limit` is an explicit search-range option (default15,
maximum30). Larger ranges require raw quadrature qualification. It does not
alter the finite material stock or electrical/thermal inventories. None of
these offline search changes installs a new native material profile.

The linear observer's `--age-transport-limit` controls only the upper search
bound on the two nonnegative diffusion-time sensitivities (default400,
maximum2000). Enlarged values are refused for other observer laws. The chosen
range is recorded in the plan/profile; qualifying the resulting trajectory
remains mandatory. It does not relax a physical stock or ledger constraint.

## Robust capacity fitting and the displayed aging trend

The offline NCR fitter has an explicit `--capacity-loss soft-l1-v1` mode.
For each raw capacity error, z = (model − measurement) / 0.1 Ah. The squared
residual is 2 (sqrt(1 + z²) − 1), averaged within each physical cell. Influence
is bounded for large errors; no point is removed. This mode removes the old
adjacent-error-difference term and refuses `--tolerance-priority`, which used
quartic outlier amplification. Voltage observations retain their existing
own-cutoff/overlap objective. Old scores remain reproducible in `legacy` mode;
scores from different objective versions must not be compared.

This is a fitting criterion, not a relaxed validation criterion. Reports retain
raw RMS, maximum error, and the count within 0.1 Ah, including held-out repeats.
Raw data, forcing histories, physical stocks, and train/validation roles remain
unchanged. No measured-capacity smoothing supplies synthetic training targets.

A conditional capacity prediction uses each reference test's actual temperature
and initial voltage. Connecting those predictions can create apparent aging
zigzags even when the integrated damage is smooth. In robust mode the monitor
therefore draws those predictions as markers, with their unmodified residuals.
The separate labelled curve uses 161 actual aging-state samples and a common
25°C, 3.35 A, initial 4.2 V discharge with the existing 2.5 V cutoff. It is a
constant-condition diagnostic, not a corrected experiment or evidence of a fit.
A real change in the integrated state remains visible; no spline or monotonic
clamp is applied. These changes belong to offline research, not the CUDA core.

`--freeze-fresh-capacity-scale` fixes the common inventory normalization to
`dynamic_electrical.reference_capacity_ah`, determined from fresh-cell electrical
characterization. It removes parameter6 from fitting without changing initial
aging stocks or forcing. This is separate from `--initial-reference-boundary`.
A seed that requires this constraint cannot silently reopen the capacity scale.
The change corrects an independently observed fresh-capacity bias; it does not
add an offset to predicted discharge capacity.

The selected follow-up objective is `--capacity-loss mean-square-v1`: ordinary
per-cell mean square in raw Ah, without quartic amplification or neighboring
residual differences. A soft-L1 trial reduced the weight of an entire poorly
predicted cell and improved its score while worsening raw RMS; it was rejected.
Mean-square mode retains systematic cell bias instead of classifying it as
noise. The diagnostic trend/conditional-marker distinction remains the same.

`--capacity-coordinate-cell 2_130` is an optional offline search transformation
for the narrow kinetic feedback valley. The selected cell must belong to the
training split. Its *predicted* first-repeat mean capacity replaces shared
coefficient1 as a free search coordinate. A bounded scalar inverse recovers
coefficient1 before evaluating the unchanged physical model and objective on
every cell. The measured mean is not imposed, no cell gets its own coefficient,
and all recorded parameters are converted back to physical coefficients.
Unresolvable inverses are rejected rather than clipped. Direct differences in
the new coordinates avoid cancellation between very large physical derivatives.
Known-solution tests and a measured-history derivative check qualify this search
mechanic independently of experimental fit. It does not alter the CUDA core.

`--stop-at-capacity-rmse 0.1` ends the bounded search after an accepted point
meets the declared raw training RMS target. It does not change the objective or
assert optimizer stationarity, numerical qualification, or validation success.
The campaign still freezes that physical candidate and performs its separate
checks; maximum errors and the number of points within tolerance remain visible.


### Optional variational search derivative

`--forcing-float64` records `forcing_arithmetic: float64-moments-v1` in the
profile. Joint covariance products use double intermediates; stored moments
and all boundary data stay unchanged. Older profiles default to their legacy
arithmetic. The simulator clears forcing caches when this explicit version
changes. Seeds must be replayed after the change.

`--variational-jacobian` is restricted to the qualified two-state law with
independent recovery activation, warm pulse forcing, linear transport and the
ordinary own-cutoff capacity loss. It integrates the variational equations,
uses the existing cutoff/voltage tangents and applies the implicit coordinate
chain rule. Every accepted proposal still uses the original objective solvers.
Unsupported constitutive variants or disagreement at the derivative center
fail explicitly. This is offline search acceleration, not a new aging law or
native/CUDA promotion. Numerical and experimental qualification remain separate.

### Adaptive measured forcing intervals

`ncr_thermal_inputs --adaptive-load 0.1 0.01 0.25` optionally refines the
selected intervals using total variation of original current (A), voltage (V)
and temperature (K). These are numerical resolution settings, not fitted
material coefficients. Refinement occurs before charge/calendar aggregation;
all previously selected reference boundaries remain, and raw test boundaries
are bracketed. Total variation preserves short pulses even when interval
endpoint values agree. Constant regions retain their existing coarse step.

The input base grid remains the finest available resolution. Metadata reports
intervals where even that floor exceeds the variation budget; this is not a
claim that those pulses are temporally resolved. Check actual model-to-model
capacity convergence against a finer history before adopting generated inputs.
The separate adaptive state integrator is unchanged. The selector never reads
measured capacity targets or modifies physical laws, charge or duration totals.


### Retained NCR18650B working profile (21 November 2026)

The current closed development stage uses
`examples/battery-models/panasonic-ncr18650b-thermal-aging-research-v2.json`.
Carry this compatible coefficient seed forward, with fresh trajectory and score
recomputation. Research-v1 remains archived. The v2 profile and development
registry are candidates, not native defaults or independently validated laws.

Frozen capacity RMS is0.121Ah on33 fitted first repeats,0.122Ah on their second
repeats and0.128Ah on29 other cells. Individual errors reach0.716Ah; the original
0.1Ah training target remains unmet. Ten numerical checks pass the declared
0.1Ah screen, with130 near that boundary and the other nine below0.0036Ah.
Final37 cells remain sealed. See
`data/model-registry/reports/ncr18650b-aging-stage-20261121.json` and the model
journal for all per-stage evidence, practical stopping rationale and limits.
