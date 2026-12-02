// Interface texts in Kazakh, Russian and English.
//
// Every text on screen has a key. HTML elements carry data-i18n="key" and
// applyI18n() fills them in; JavaScript uses t("key", {n: 3}).
// Kazakh is the default when the phone is set to Kazakh, Russian when it is
// set to Russian, English otherwise. The choice is remembered on the phone.

export const LANGS = { kk: "Қазақша", ru: "Русский", en: "English" };

const TEXT = {
  // --- general -----------------------------------------------------------
  app_tagline: {
    kk: "Жөтел дыбысы бойынша туберкулезді алдын ала іріктеу",
    ru: "Сортировка на туберкулёз по звуку кашля",
    en: "Cough-based tuberculosis triage",
  },
  lang_label: { kk: "Тіл", ru: "Язык", en: "Language" },
  demo_banner: {
    kk: "ДЕМО: ТБ моделі синтетикалық деректермен оқытылған, ТБ қаупінің мағынасы жоқ.",
    ru: "ДЕМО: модель ТБ обучена на синтетических данных, риск ТБ ничего не значит.",
    en: "DEMO: the TB model is trained on synthetic data, so the TB risk means nothing.",
  },
  loading_models: { kk: "Модельдер жүктелуде…", ru: "Загрузка моделей…", en: "Loading models…" },
  models_ready: {
    kk: "Дайын. Барлық талдау осы телефонда жасалады.",
    ru: "Готово. Весь анализ выполняется на этом телефоне.",
    en: "Ready. All analysis happens on this phone.",
  },
  offline_ready: {
    kk: "Интернетсіз жұмыс істеуге сақталды",
    ru: "Сохранено для работы без интернета",
    en: "Saved for offline use",
  },
  models_failed: {
    kk: "Модельдерді жүктеу мүмкін болмады: {error}",
    ru: "Не удалось загрузить модели: {error}",
    en: "Could not load the models: {error}",
  },

  // --- home --------------------------------------------------------------
  home_title: {
    kk: "Жөтел бойынша туберкулезді іріктеу",
    ru: "Сортировка на туберкулёз по кашлю",
    en: "TB triage from a cough",
  },
  home_lead: {
    kk: "5 жөтелді жазып, бірнеше сұрақ қояды және кімді туберкулезге тексеруге жіберу керектігін көрсетеді. Интернет қажет емес.",
    ru: "Записывает 5 покашливаний, задаёт несколько вопросов и подсказывает, кого направить на анализ на туберкулёз. Интернет не нужен.",
    en: "Records 5 coughs, asks a few questions and shows who should be tested for tuberculosis. No internet needed.",
  },
  step_consent: { kk: "Келісім", ru: "Согласие", en: "Consent" },
  step_questions: { kk: "Сұрақтар", ru: "Вопросы", en: "Questions" },
  step_coughs: { kk: "Жөтел", ru: "Кашель", en: "Coughs" },
  btn_new: { kk: "Жаңа науқас", ru: "Новый пациент", en: "New patient" },
  btn_sample: { kk: "Үлгі жазбаны талдау", ru: "Анализ примера записи", en: "Analyse a sample recording" },
  btn_file: { kk: "Аудиофайлды талдау", ru: "Анализ аудиофайла", en: "Analyse an audio file" },
  btn_log: { kk: "Журнал", ru: "Журнал", en: "Log" },
  btn_about: { kk: "Бағдарлама туралы", ru: "О программе", en: "About" },

  // --- consent -----------------------------------------------------------
  consent_title: { kk: "Бастамас бұрын", ru: "Перед началом", en: "Before you start" },
  consent_text: {
    kk: "Науқасқа түсіндіріңіз: телефон бірнеше жөтелді жазып алады. Жазба осы телефонның өзінде талданады, ешқайда жіберілмейді және сақталмайды. Бұл диагноз емес: ол кімге туберкулезге талдау қажет екенін шешуге көмектеседі.",
    ru: "Объясните пациенту: телефон запишет несколько покашливаний. Запись анализируется на этом телефоне, никуда не отправляется и не сохраняется. Это не диагноз: программа помогает решить, кому нужен анализ на туберкулёз.",
    en: "Explain to the patient: the phone will record a few coughs. The recording is analysed on this phone and is not sent or stored anywhere. This is not a diagnosis: it helps decide who needs a TB test.",
  },
  consent_infection: {
    kk: "Инфекциялық қауіпсіздік: желдетілетін бөлмеде немесе далада жазыңыз, респиратор (FFP2/N95) киіңіз. Науқас басқа адамдардан теріс қарап жөтелсін.",
    ru: "Инфекционная безопасность: записывайте в проветриваемом помещении или на улице, наденьте респиратор (FFP2/N95). Пациент кашляет в сторону от других людей.",
    en: "Infection control: record in a well-ventilated room or outdoors and wear a respirator (FFP2/N95). The patient coughs away from other people.",
  },
  consent_check: { kk: "Науқас келісті", ru: "Пациент согласен", en: "The patient agrees" },
  btn_next: { kk: "Әрі қарай", ru: "Далее", en: "Next" },
  btn_back: { kk: "Артқа", ru: "Назад", en: "Back" },

  // --- questions ---------------------------------------------------------
  q_title: { kk: "Сұрақтар", ru: "Вопросы", en: "Questions" },
  q_hint: {
    kk: "Білетініңізді белгілеңіз. «Білмеймін» деп таңдауға болады.",
    ru: "Отметьте то, что известно. Можно выбрать «Не знаю».",
    en: "Answer what you know. “Don't know” is fine.",
  },
  q_progress: {
    kk: "{total} сұрақтың {n}-іне жауап берілді",
    ru: "Отвечено {n} из {total}",
    en: "Answered {n} of {total}",
  },
  q_model_fusion: {
    kk: "Жауаптар жеткілікті: нәтиже жөтелді де, жауаптарды да ескереді.",
    ru: "Ответов достаточно: результат учтёт и кашель, и ответы.",
    en: "Enough answers: the result will use the cough and the answers.",
  },
  q_model_audio: {
    kk: "Жауаптар аз: нәтиже тек жөтел бойынша болады (дәлдігі төменірек).",
    ru: "Мало ответов: результат будет только по кашлю (менее точно).",
    en: "Too few answers: the result will use the cough only (less accurate).",
  },
  btn_skip: { kk: "Сұрақтарды өткізу", ru: "Пропустить вопросы", en: "Skip questions" },
  btn_to_recording: { kk: "Әрі қарай: жөтелді жазу", ru: "Далее: запись кашля", en: "Next: record coughs" },
  yes: { kk: "Иә", ru: "Да", en: "Yes" },
  no: { kk: "Жоқ", ru: "Нет", en: "No" },
  unknown: { kk: "Білмеймін", ru: "Не знаю", en: "Don't know" },
  male: { kk: "Ер", ru: "Мужской", en: "Male" },
  female: { kk: "Әйел", ru: "Женский", en: "Female" },
  weeks_lt1: { kk: "1 аптадан аз", ru: "Меньше 1 недели", en: "Under 1 week" },
  weeks_1_2: { kk: "1–2 апта", ru: "1–2 недели", en: "1–2 weeks" },
  weeks_3_4: { kk: "3–4 апта", ru: "3–4 недели", en: "3–4 weeks" },
  weeks_gt4: { kk: "4 аптадан көп", ru: "Больше 4 недель", en: "Over 4 weeks" },
  unit_years: { kk: "жас", ru: "лет", en: "years" },
  unit_kg: { kk: "кг", ru: "кг", en: "kg" },
  unit_cm: { kk: "см", ru: "см", en: "cm" },
  bmi_value: { kk: "ДСИ: {bmi}", ru: "ИМТ: {bmi}", en: "BMI: {bmi}" },
  check_number: { kk: "Санды тексеріңіз", ru: "Проверьте число", en: "Check the number" },

  // feature names (also used in "Why?" explanations)
  f_age: { kk: "Жасы", ru: "Возраст", en: "Age" },
  f_sex_male: { kk: "Жынысы", ru: "Пол", en: "Sex" },
  f_bmi: { kk: "Дене салмағының индексі (ДСИ)", ru: "Индекс массы тела (ИМТ)", en: "Body-mass index (BMI)" },
  f_weight: { kk: "Салмағы", ru: "Вес", en: "Weight" },
  f_height: { kk: "Бойы", ru: "Рост", en: "Height" },
  f_cough_weeks: { kk: "Жөтел қанша уақыттан бері?", ru: "Сколько длится кашель?", en: "How long has the cough lasted?" },
  f_haemoptysis: { kk: "Жөтелгенде қан шығады", ru: "Кровь при кашле", en: "Coughing up blood" },
  f_fever: { kk: "Дене қызуы көтеріледі", ru: "Повышенная температура", en: "Fever" },
  f_night_sweats: { kk: "Түнде терлейді", ru: "Ночная потливость", en: "Night sweats" },
  f_weight_loss: { kk: "Салмағы азайды", ru: "Потеря веса", en: "Weight loss" },
  f_chest_pain: { kk: "Кеуде ауырады", ru: "Боль в груди", en: "Chest pain" },
  f_short_breath: { kk: "Ентігу", ru: "Одышка", en: "Shortness of breath" },
  f_prev_tb: { kk: "Бұрын туберкулезбен ауырған", ru: "Раньше болел(а) туберкулёзом", en: "Had TB before" },
  f_smoker: { kk: "Қазір темекі шегеді", ru: "Курит сейчас", en: "Smokes now" },
  f_audio_score: { kk: "Жөтел дыбысы", ru: "Звук кашля", en: "Cough sound" },
  f_cough_weeks_short: { kk: "Жөтел ұзақтығы", ru: "Длительность кашля", en: "Cough duration" },

  // --- recording -----------------------------------------------------------
  rec_title: { kk: "Жөтелді жазу", ru: "Запись кашля", en: "Record coughs" },
  rec_instr: {
    kk: "Телефонды науқастың аузынан 30–50 см қашықтықта ұстаңыз. Науқас бір сәт үндемей тұрсын, содан кейін қысқа үзілістермен 5 рет қатты жөтелсін.",
    ru: "Держите телефон в 30–50 см ото рта пациента. Пациент секунду молчит, затем сильно кашляет 5 раз с короткими паузами.",
    en: "Hold the phone 30–50 cm from the patient's mouth. The patient stays quiet for a moment, then coughs strongly 5 times with short pauses.",
  },
  btn_start_rec: { kk: "Жазуды бастау", ru: "Начать запись", en: "Start recording" },
  btn_stop: { kk: "Тоқтатып, талдау", ru: "Остановить и анализировать", en: "Stop and analyse" },
  btn_cancel: { kk: "Болдырмау", ru: "Отмена", en: "Cancel" },
  rec_ready: {
    kk: "Науқас дайын болғанда, батырманы басыңыз.",
    ru: "Нажмите кнопку, когда пациент будет готов.",
    en: "Press the button when the patient is ready.",
  },
  rec_quiet: {
    kk: "Тыныштық… айналадағы шуды өлшеп жатырмыз",
    ru: "Тишина… измеряем фоновый шум",
    en: "Quiet please… measuring the background",
  },
  rec_cough: { kk: "Жөтеліңіз!", ru: "Кашляйте!", en: "Cough now!" },
  rec_counter: {
    kk: "Естілген жөтел: {n} / {target}",
    ru: "Услышано покашливаний: {n} из {target}",
    en: "Coughs heard: {n} of {target}",
  },
  rec_time: { kk: "{s} / {max} с", ru: "{s} из {max} с", en: "{s} of {max} s" },
  rec_level: { kk: "Дыбыс деңгейі", ru: "Уровень звука", en: "Sound level" },
  mic_denied: {
    kk: "Микрофонға рұқсат жоқ. Браузер баптауларында микрофонға рұқсат беріңіз.",
    ru: "Нет доступа к микрофону. Разрешите микрофон в настройках браузера.",
    en: "No access to the microphone. Allow the microphone in the browser settings.",
  },
  mic_unavailable: {
    kk: "Бұл браузер дыбыс жаза алмайды. «Аудиофайлды талдау» батырмасын қолданыңыз.",
    ru: "Этот браузер не может записывать звук. Используйте «Анализ аудиофайла».",
    en: "This browser cannot record audio. Use “Analyse an audio file”.",
  },

  // --- analysing -----------------------------------------------------------
  an_title: { kk: "Телефонда талдау…", ru: "Анализ на телефоне…", en: "Analysing on this phone…" },
  an_find: { kk: "Жазбадан дыбыстарды іздеу", ru: "Поиск звуков в записи", en: "Finding sounds in the recording" },
  an_detect: { kk: "Қай дыбыстар жөтел екенін тексеру", ru: "Проверка: какие звуки — кашель", en: "Checking which sounds are coughs" },
  an_tb: { kk: "Жөтелді талдау (ТБ моделі)", ru: "Анализ кашля (модель ТБ)", en: "Analysing the coughs (TB model)" },
  an_risk: { kk: "Жауаптармен біріктіру", ru: "Объединение с ответами", en: "Combining with the answers" },

  // --- result --------------------------------------------------------------
  level_high: { kk: "Жоғары қауіп", ru: "Высокий риск", en: "High risk" },
  level_medium: { kk: "Жоғарылаған қауіп", ru: "Повышенный риск", en: "Raised risk" },
  level_low: { kk: "Төмен қауіп", ru: "Низкий риск", en: "Low risk" },
  advice_high: {
    kk: "Бірінші кезекте бүгін туберкулезге тексеруге жіберіңіз (қақырық, Xpert MTB/RIF). Кеуде рентгенін де қарастырыңыз.",
    ru: "В первую очередь направьте сегодня на анализ на туберкулёз (мокрота, Xpert MTB/RIF). Рассмотрите также рентген грудной клетки.",
    en: "Refer for a TB test today, as a priority (sputum Xpert MTB/RIF). Also consider a chest X-ray.",
  },
  advice_medium: {
    kk: "Туберкулезге тексеруге жіберіңіз (қақырық, Xpert MTB/RIF).",
    ru: "Направьте на анализ на туберкулёз (мокрота, Xpert MTB/RIF).",
    en: "Refer for a TB test (sputum Xpert MTB/RIF).",
  },
  advice_low: {
    kk: "Туберкулез ықтималдығы төменірек. Жөтел 2 аптадан ұзаққа созылса немесе туберкулезге күдік болса, бәрібір жіберіңіз.",
    ru: "Туберкулёз менее вероятен. Если кашель длится больше 2 недель или есть подозрение на ТБ, всё равно направьте на анализ.",
    en: "TB is less likely. If the cough lasts more than 2 weeks or you suspect TB, refer anyway.",
  },
  not_diagnosis: {
    kk: "Бұл диагноз емес, алдын ала іріктеуге көмек. Шешімді медицина қызметкері қабылдайды.",
    ru: "Это не диагноз, а помощь в сортировке. Решение принимает медработник.",
    en: "This is a triage aid, not a diagnosis. The health worker decides.",
  },
  why_title: { kk: "Неге мұндай нәтиже?", ru: "Почему такой результат?", en: "Why this result?" },
  reason_up: { kk: "қауіпті арттырды", ru: "повысило риск", en: "raised the risk" },
  reason_down: { kk: "қауіпті азайтты", ru: "снизило риск", en: "lowered the risk" },
  model_fusion: { kk: "Модель: жөтел + сұрақтар", ru: "Модель: кашель + вопросы", en: "Model: cough + questions" },
  model_audio_only: { kk: "Модель: тек жөтел", ru: "Модель: только кашель", en: "Model: cough only" },
  coughs_used: { kk: "Талданған жөтел: {n}", ru: "Проанализировано покашливаний: {n}", en: "Coughs analysed: {n}" },
  gauge_caption: {
    kk: "Науқастың қауіп шкаласындағы орны",
    ru: "Положение пациента на шкале риска",
    en: "Where this patient sits on the risk scale",
  },
  btn_details: { kk: "Мамандарға арналған толық ақпарат", ru: "Подробности для специалистов", en: "Details for experts" },
  btn_record_again: { kk: "Қайта жазу", ru: "Записать снова", en: "Record again" },
  btn_home: { kk: "Басты бетке", ru: "На главную", en: "Back to start" },

  // --- details -------------------------------------------------------------
  det_waveform: {
    kk: "Жазба (16 кГц) және табылған дыбыстар",
    ru: "Запись (16 кГц) и найденные звуки",
    en: "Recording (16 kHz) and the sounds found",
  },
  legend_cough: { kk: "жөтел, қолданылды", ru: "кашель, использован", en: "cough, used" },
  legend_other: { kk: "басқа дыбыс, алынып тасталды", ru: "другой звук, отброшен", en: "other sound, ignored" },
  det_events: { kk: "Дыбыс оқиғалары", ru: "Звуковые события", en: "Sound events" },
  col_time: { kk: "с", ru: "с", en: "s" },
  col_snr: { kk: "дБ", ru: "дБ", en: "dB" },
  col_det: { kk: "Детектор", ru: "Детектор", en: "Detector" },
  col_cough: { kk: "Жөтел?", ru: "Кашель?", en: "Cough?" },
  col_tb: { kk: "ТБ", ru: "ТБ", en: "TB" },
  det_events_note: {
    kk: "с — дыбыстың басталу уақыты; дБ — дыбыстың фоннан қаншалықты қатты екені; Детектор және ТБ — модельдердің логиттері (0-ден жоғары = «иә» жағына).",
    ru: "с — время начала звука; дБ — насколько звук громче фона; Детектор и ТБ — логиты моделей (больше 0 = ближе к «да»).",
    en: "s — when the sound starts; dB — how much louder than the background; Detector and TB — model logits (above 0 = leaning to “yes”).",
  },
  det_contrib: {
    kk: "Әр жауаптың қауіп бағасына үлесі",
    ru: "Вклад каждого ответа в оценку риска",
    en: "What each answer added to the risk score",
  },
  det_contrib_note: {
    kk: "Үлес = салмақ × (мән − орташа) / стандартты ауытқу. Қызыл — қауіпті арттырады, көк — азайтады.",
    ru: "Вклад = вес × (значение − среднее) / стандартное отклонение. Красное повышает риск, синее снижает.",
    en: "Contribution = weight × (value − mean) / standard deviation. Red raises the risk, blue lowers it.",
  },
  det_numbers: { kk: "Сандар", ru: "Числа", en: "Numbers" },
  det_intercept: { kk: "Бастапқы мән (бос мүше)", ru: "Начальное значение (свободный член)", en: "Starting point (intercept)" },
  det_audio_score: { kk: "Жөтел бағасы (ТБ логиттерінің орташасы)", ru: "Оценка кашля (средний логит ТБ)", en: "Cough score (mean TB logit)" },
  det_risk_logit: { kk: "Қауіп бағасы (логит)", ru: "Оценка риска (логит)", en: "Risk score (logit)" },
  det_threshold: { kk: "Жіберу шегі (сезімталдық ≥ 90%)", ru: "Порог направления (чувствительность ≥ 90%)", en: "Referral threshold (sensitivity ≥ 90%)" },
  det_high: { kk: "Жоғары қауіп шегі", ru: "Порог высокого риска", en: "High-risk threshold" },
  det_probability: {
    kk: "Оқыту деректеріндегі ықтималдық",
    ru: "Вероятность в обучающих данных",
    en: "Probability in the training data",
  },
  det_probability_note: {
    kk: "Бұл сіздің аймағыңыздағы ықтималдық емес: туберкулездің таралуы әр жерде әртүрлі.",
    ru: "Это не вероятность для вашего района: распространённость туберкулёза везде разная.",
    en: "Not the probability for your area: TB prevalence differs between places.",
  },
  det_noise: { kk: "Фондық шу", ru: "Фоновый шум", en: "Background noise" },
  btn_save_wav: { kk: "Жазбаны сақтау (.wav)", ru: "Сохранить запись (.wav)", en: "Save recording (.wav)" },
  det_save_note: {
    kk: "Осы жазбаны Python-да тексеру үшін: python -m tynys.pipeline файл.wav",
    ru: "Чтобы проверить ту же запись в Python: python -m tynys.pipeline файл.wav",
    en: "To check the same recording in Python: python -m tynys.pipeline file.wav",
  },
  yes_short: { kk: "иә", ru: "да", en: "yes" },
  no_short: { kk: "жоқ", ru: "нет", en: "no" },

  // --- errors --------------------------------------------------------------
  err_title: { kk: "Қайта жазыңыз", ru: "Запишите ещё раз", en: "Please record again" },
  err_too_loud: {
    kk: "Тым қатты: дыбыс бұрмаланды. Телефонды алысырақ ұстап, қайта жазыңыз.",
    ru: "Слишком громко: звук искажён. Держите телефон дальше и запишите снова.",
    en: "Too loud: the sound was distorted. Hold the phone further away and record again.",
  },
  err_no_sound: {
    kk: "Дыбыс табылмады. Микрофонды тексеріп, қайта жазыңыз.",
    ru: "Звук не найден. Проверьте микрофон и запишите снова.",
    en: "No sound was found. Check the microphone and record again.",
  },
  err_not_enough: {
    kk: "Танылған жөтел: {n} (кемінде {min} керек). Тынышырақ жерде қайта жазыңыз.",
    ru: "Распознано покашливаний: {n} (нужно не меньше {min}). Запишите снова в более тихом месте.",
    en: "Coughs recognised: {n} (at least {min} needed). Record again in a quieter place.",
  },
  err_file: {
    kk: "Файлды оқу мүмкін болмады: {error}",
    ru: "Не удалось прочитать файл: {error}",
    en: "Could not read the file: {error}",
  },
  err_generic: { kk: "Қате орын алды: {error}", ru: "Что-то пошло не так: {error}", en: "Something went wrong: {error}" },

  // --- log ---------------------------------------------------------------
  log_title: { kk: "Журнал", ru: "Журнал", en: "Log" },
  log_privacy: {
    kk: "Тек нәтиже осы телефонда сақталады: аудио, есім және жауаптар сақталмайды.",
    ru: "На этом телефоне хранится только результат: без аудио, имён и ответов.",
    en: "Only the result is kept, on this phone: no audio, no names, no answers.",
  },
  log_summary: { kk: "Тексерілді: {n}, жіберілді: {r}", ru: "Обследовано: {n}, направлено: {r}", en: "Screened: {n}, referred: {r}" },
  log_empty: { kk: "Әзірге бос.", ru: "Пока пусто.", en: "Nothing yet." },
  btn_export_csv: { kk: "CSV экспорттау", ru: "Экспорт CSV", en: "Export CSV" },
  btn_clear: { kk: "Тазарту", ru: "Очистить", en: "Clear" },
  btn_clear_confirm: {
    kk: "Барлығын өшіру үшін тағы басыңыз",
    ru: "Нажмите ещё раз, чтобы удалить всё",
    en: "Tap again to delete everything",
  },
  col_when: { kk: "Қашан", ru: "Когда", en: "When" },
  col_result: { kk: "Нәтиже", ru: "Результат", en: "Result" },
  col_model: { kk: "Модель", ru: "Модель", en: "Model" },
  col_coughs: { kk: "Жөтел", ru: "Кашель", en: "Coughs" },

  // --- about ---------------------------------------------------------------
  about_title: { kk: "Бағдарлама туралы", ru: "О программе", en: "About" },
  about_what: {
    kk: "Tynys («тыныс») — INFOMATRIX-ASIA 2027 байқауына жасалған зерттеу прототипі. Ол сертификатталған медициналық бұйым емес және диагноз қоймайды.",
    ru: "Tynys («дыхание» по-казахски) — исследовательский прототип для INFOMATRIX-ASIA 2027. Это не сертифицированное медицинское изделие, и он не ставит диагноз.",
    en: "Tynys (“breath” in Kazakh) is a research prototype built for INFOMATRIX-ASIA 2027. It is not a certified medical device and does not make a diagnosis.",
  },
  about_privacy: {
    kk: "Құпиялылық: жазба телефоннан шықпайды. Қосымшаның сервері жоқ, ал беттің қауіпсіздік саясаты деректерді басқа сайттарға жіберуге тыйым салады.",
    ru: "Конфиденциальность: запись не покидает телефон. У приложения нет сервера, а политика безопасности страницы запрещает отправку данных на другие сайты.",
    en: "Privacy: the recording never leaves the phone. The app has no server, and the page's security policy blocks sending data to any other site.",
  },
  about_models: { kk: "Модельдер", ru: "Модели", en: "Models" },
  about_version: { kk: "Нұсқа", ru: "Версия", en: "Version" },
  about_exported: { kk: "Экспортталды (UTC)", ru: "Экспорт (UTC)", en: "Exported (UTC)" },
  about_note: { kk: "Ескертпе", ru: "Примечание", en: "Note" },
  about_trained_on: { kk: "ТБ моделі оқытылған деректер", ru: "Модель ТБ обучена на", en: "TB model trained on" },
  about_trained_detector: { kk: "Жөтел детекторы оқытылған деректер", ru: "Детектор кашля обучен на", en: "Cough detector trained on" },
  about_oof: {
    kk: "Сезімталдық / ерекшелік (кросс-валидация, бір жазба)",
    ru: "Чувствительность / специфичность (кросс-валидация, одна запись)",
    en: "Sensitivity / specificity (cross-validation, one recording)",
  },
  about_pending: { kk: "әлі өлшенбеген", ru: "ещё не измерено", en: "not measured yet" },
  about_credits: { kk: "Деректер мен кітапханалар", ru: "Данные и библиотеки", en: "Data and libraries" },
  about_credits_text: {
    kk: "Оқыту деректері: CIDRZ Zambia TB cough dataset (ODbL), ESC-50 (CC BY-NC) және Coswara (IISc, CC BY 4.0). Басқа елде тексеру: TBscreen (Вашингтон университеті). Үлгі жазба: Coswara (CC BY 4.0). Модельдерді іске қосу: ONNX Runtime Web (MIT). Толық сілтемелер README файлында.",
    ru: "Данные для обучения: CIDRZ Zambia TB cough dataset (ODbL), ESC-50 (CC BY-NC) и Coswara (IISc, CC BY 4.0). Проверка в другой стране: TBscreen (Вашингтонский университет). Пробная запись: Coswara (CC BY 4.0). Запуск моделей: ONNX Runtime Web (MIT). Полные ссылки в файле README.",
    en: "Training data: CIDRZ Zambia TB cough dataset (ODbL), ESC-50 (CC BY-NC) and Coswara (IISc, CC BY 4.0). Test in another country: TBscreen (University of Washington). Sample recording: Coswara (CC BY 4.0). Model runtime: ONNX Runtime Web (MIT). Full citations are in the README.",
  },
};

const KEY = "tynys.lang";
let current = "en";

function initialLanguage() {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved && LANGS[saved]) return saved;
  } catch { /* storage blocked: fall through */ }
  const nav = (globalThis.navigator?.language || "en").toLowerCase();
  if (nav.startsWith("kk")) return "kk";
  if (nav.startsWith("ru")) return "ru";
  return "en";
}

export function getLang() {
  return current;
}

export function setLang(lang) {
  current = LANGS[lang] ? lang : "en";
  if (globalThis.document) document.documentElement.lang = current;
  try { localStorage.setItem(KEY, current); } catch { /* not important */ }
}

/** Text for `key` in the current language, with {placeholders} filled in. */
export function t(key, vars = {}) {
  const entry = TEXT[key];
  if (!entry) return key;
  const text = entry[current] ?? entry.en;
  return text.replace(/\{(\w+)\}/g, (_, name) => (name in vars ? String(vars[name]) : `{${name}}`));
}

export function hasText(key) {
  return key in TEXT;
}

/** Fill every element that has data-i18n="key" (and data-i18n-aria for labels). */
export function applyI18n(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
}

/** Number with the local decimal separator (1,5 in kk/ru, 1.5 in en). */
export function fmt(x, digits = 1) {
  const locale = { kk: "kk-KZ", ru: "ru-RU", en: "en-GB" }[current];
  try {
    return new Intl.NumberFormat(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
  } catch {
    return x.toFixed(digits);
  }
}

setLang(initialLanguage());

export const ALL_TEXT = TEXT;   // for the test that checks every key has 3 languages
