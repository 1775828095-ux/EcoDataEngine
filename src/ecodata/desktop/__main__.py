import argparse
import json
import os
import re
from datetime import datetime
from pathlib import PurePosixPath
import sys
from pathlib import Path
from ecodata.core.temporary import TemporaryDirectory
# Metadata inspection does not need a machine-wide BLAS thread pool. Respect
# explicitly configured limits and let numerical backends manage their own work.
for thread_variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(thread_variable, '1')

from PySide6.QtCore import Qt, QObject, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QIcon, QPixmap, QTextCursor
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,
    QPushButton,QMenu,QLineEdit,QComboBox,QLabel,QPlainTextEdit,QFileDialog,QTabWidget,
    QTableWidget,QTableWidgetItem,QAbstractItemView,QSplitter,QCheckBox,QScrollArea,
    QFrame,QHeaderView,QStackedWidget,QMessageBox,QInputDialog,QDialog,QDialogButtonBox)
from ecodata.models.requirements import RequirementStore
from .scan import Scanner, assert_current
from . import service as s
from . import discovery, output_review, recommendations, request_batches
from .result_cards import ResultCards
from .i18n import Language
from .theme import STYLE, mark, warning_mark
from .workspace_ui import SideDrawer, card_shadow
from .live_log import LogTrigger, LiveTimeline
from .principles import PrinciplesButton
from .empty_state import EmptyDataIllustration

class Job(QObject):
    done=Signal(object,object)
    progress=Signal(str)
    batch_feedback=Signal(object)
    def __init__(self,fn,*,with_feedback=False):
        super().__init__()
        self.fn=fn
        self.with_feedback=with_feedback

    @Slot()
    def run(self):
        try:
            def progress(message):
                self.progress.emit(json.dumps(message,ensure_ascii=False,default=str) if isinstance(message,dict) else str(message))
            args=(progress,self.batch_feedback.emit) if self.with_feedback else (progress,)
            self.done.emit(self.fn(*args),None)
        except Exception as exc: self.done.emit(None,exc)

def page():
    e=QPlainTextEdit()
    e.setReadOnly(True)
    return e

def render_local_check(record, labels):
    title=labels.get(record["check"],"超出授权的核验")
    terms={"equivalent":"单位等价","convertible":"单位可换算",
           "physical_identity_unconfirmed":"物理量未确认","unit_unknown":"单位未知",
           "unit_not_convertible":"单位不可换算",
           "ranges_overlap":"时间范围重叠","ranges_disjoint":"时间范围不重叠",
           "sampled_ranges_overlap":"抽样时间范围重叠",
           "overlap":"抽样坐标范围重叠","disjoint":"抽样坐标范围未重叠","unknown":"关系待核验"}
    if record["status"]=="outside_scope":
        text="超出授权范围"
    elif record["status"]!="checked":
        reasons={"sample_format_unavailable":"此文件格式尚未识别到可读取的数值字段",
                 "no_numeric_samples":"抽样未取得有限的数值",
                 "preprocessing_plan_missing":"尚未提供完整的统计窗口和换算方案",
                 "preprocessing_evidence_missing":"前处理依据尚未核实",
                 "position_verification_needs_supported_coordinates":"此组合缺少当前同位置核验支持的坐标结构",
                 "sampled_time_records_not_verified_equal":"未证实抽样记录的时间与口径一致",
                 "too_few_matching_sample_locations":"本次抽样可对应位置少于 10 个，无法直接核对同位置的值",
                 "verified_geographic_coordinates_missing":"缺少可核验的地理坐标",
                 "annual_and_yearly_pair_required":"需同时提供平均年度表和逐年输出表",
                 "same_scenario_and_output_variable_unconfirmed":"未证实两表属于同一工程和同一输出变量",
                 "annual_unit_not_confirmed":"两表单位缺失或未统一",
                 "average_annual_window_unconfirmed":"未证实平均年度输出覆盖哪段年份",
                 "native_yearly_output_unreadable":"原生输出读取未完成"}
        text=reasons.get(record.get("basis"),"有效证据不足")
        if record.get("basis")=="preprocessing_evidence_missing":
            text=record["reason"]
        if record.get("basis")=="native_yearly_output_unreadable":
            source={"average_annual":"平均年度表","yearly":"逐年表"}.get(record.get("failed_output"),"输出表")
            errors={"record_column_count_mismatch":"记录列数与表头不符",
                    "unrecognized_trailing_columns":"尾部额外列缺少可识别的文本标记",
                    "invalid_numeric_value":"声明的数值列有缺测或无效值",
                    "invalid_identity_or_numeric_prefix":"对象编号、年份或声明的数值列无法解析",
                    "duplicate_year_or_invalid_value":"同一对象年份重复或数值无效",
                    "no_output_records":"没有数据记录"}
            location=f"第 {record['line']} 行" if record.get("line") else ""
            text=f"{source}{location} · {errors.get(record.get('read_error'),'本地读取器未完成解析')}"
    elif record["check"]=="preprocessing_plan":
        plan=record["plan"]
        text=f"{plan['start_year']}–{plan['end_year']} 年，目标单位 {plan['target_unit']}，已试算两来源各 {record['output_records']} 条记录"
    elif record["check"]=="annual_mean_comparison":
        period=record["year_window"]
        text=(f"{period['start_year']}–{period['end_year']} 年，共 {record['matched_objects']} 个对应对象，"
              f"{record['compared_objects']} 个覆盖完整年份，其中 {record['matching_means']} 个均值相符")
        if record.get("trailing_annotations"):
            text+=f"；已识别 {len(record['trailing_annotations'])} 行尾部附注"
    elif "sample_fields" in record:
        text="；".join(f"{item['field']} 返回 {len(item.get('perturbed_samples',[]))} 个扰动数值" for item in record["sample_fields"])
    elif "perturbed_samples" in record:
        text=f"返回 {len(record['perturbed_samples'])} 个扰动数值"
    elif "sampled_pairs" in record:
        text=f"{record['sampled_pairs']} 对抽样位置"
        if "agreement_percent" in record:
            text+=f"，一致率约 {record['agreement_percent']}%"
        else:
            text+=f"，MAE 约 {record['mae']}，RMSE 约 {record['rmse']}（统一单位）"
    elif record.get("basis")=="local_field_context":
        context=record.get("sources",[record.get("metadata",{})])
        items=[]
        for field in context:
            crs=field.get("coordinate_reference") or {}
            facts=[]
            if crs.get("status")=="declared":
                facts.append(f"坐标参考 {crs.get('authority') or '已声明'}")
            if field.get("engineering_mentions"):
                facts.append("查到工程文字引用")
            if field.get("declarations"):
                facts.append("查到字段属性")
            items.append(f"{field['field']} · {'、'.join(facts) or '未查到新增语义证据'}")
        text="；".join(items)
    elif "sources" in record:
        text="；".join(f"来源 {name} 抽样 {row['sampled']} 个，"
                       + (f"有限值约 {row['finite_percent']}%" if "finite_percent" in row else "样本不足")
                       + ("，有质量标记信息" if row["quality_flag_metadata_present"] else "")
                       for name,row in zip(("A","B"),record["sources"]))
    else:
        status=record.get("unit_status",record.get("relationship","unknown"))
        text=terms.get(status,"关系待核验")
    question=f"{record['question']} · " if record.get("question") else ""
    return f"{record['candidate']} · 自动核验 · {title} · {question}{text}"


class Window(QMainWindow):
    archive_notice = Signal(str)

    def __init__(self, *, settings=None):
        super().__init__()
        self.ui = Language(settings)
        self.setWindowTitle("模拟技术引擎 | 环境数据工作台 · 20261128-wrf-public")
        self.resize(1200,790)
        self.scanner=Scanner()
        self.decision_model=None
        self.connected_api_key=''
        from ecodata.core import credentials
        self.credential_notice=''
        try:self.saved_api_key=credentials.load()
        except OSError as exc:self.saved_api_key='';self.credential_notice=str(exc)
        self.auto_run=False
        self.auto_phase=None
        self.recommendation_review_busy=False
        self.single_continue_option=False
        self.scan=None
        from ecodata.core.temporary import sweep_abandoned
        self.startup_cleanup=sweep_abandoned()
        self.task=TemporaryDirectory(prefix="ecodata-desktop-")
        self.profiles={p["id"]:p for p in RequirementStore().all()}
        self.thread=None
        self.attempt=0
        self.run_temp=None
        self.config_fingerprint=None
        self.batch_replies={}
        self.decision_batches=[]
        self.batch_error=""
        self.batch_state={}
        self.batch_response={}
        self.batch_timer=QTimer(self)
        self.batch_timer.setSingleShot(True)
        self.batch_timer.timeout.connect(self.prepare_edited_batches)
        from .experiment_archive import RunArchive

        self.experiment_archive = RunArchive()
        self.archive_last_notice = ""
        self.archive_notice.connect(self.show_archive_notice, Qt.ConnectionType.QueuedConnection)
        self.archive_timer = QTimer(self)
        self.archive_timer.timeout.connect(self.retry_experiment_archive)
        self.archive_timer.start(60_000)
        QTimer.singleShot(0, self.retry_experiment_archive)
        self.root=QWidget()
        self.root.setObjectName('workspaceSurface')
        self.setCentralWidget(self.root)
        root=QVBoxLayout(self.root)
        root.setContentsMargins(28,20,28,12)
        root.setSpacing(15)
        logo=mark()
        self.setWindowIcon(QIcon(logo))
        header=QHBoxLayout()
        header.setSpacing(11)
        emblem=QLabel()
        emblem.setPixmap(logo)
        header.addWidget(emblem)
        brand=QVBoxLayout()
        brand.setSpacing(0)
        title=QLabel("模拟技术引擎")
        title.setObjectName("title")
        subtitle=QLabel("环境数据准备工作台")
        subtitle.setObjectName("subtitle")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch()
        self.drawer=SideDrawer(self)
        self.principles_button=PrinciplesButton(self)
        self.language_button = self.button(header, "English", self.toggle_language)
        self.language_button.setObjectName("languageToggle")
        self.language_button.setMinimumWidth(100)
        header.addWidget(self.principles_button)
        self.technical_toggle=self.button(header,'</>',self.open_technical)
        self.technical_toggle.setToolTip('查看技术记录')
        self.technical_toggle.setAccessibleName('查看技术记录')
        root.addLayout(header)
        self.current_issues=[]
        self.problem_panel=QFrame()
        self.problem_panel.setObjectName('issueBanner')
        card_shadow(self.problem_panel)
        warning=QHBoxLayout(self.problem_panel)
        warning.setContentsMargins(24,10,24,10)
        warning.setSpacing(11)
        icon=QLabel(objectName='issueBannerIcon')
        icon.setPixmap(warning_mark())
        warning.addWidget(icon)
        self.problem_title=QLabel()
        self.problem_title.setObjectName('issueBannerText')
        self.problem_title.setWordWrap(True)
        warning.addWidget(self.problem_title,1)
        self.issue_button=self.button(warning,'查看并处理',self.open_issues)
        self.problem_panel.hide()

        self.issue_details=QWidget()
        problems=QVBoxLayout(self.issue_details)
        problems.setContentsMargins(0,0,0,0)
        heading=QHBoxLayout()
        self.issue_count=QLabel()
        heading.addWidget(self.issue_count,1)
        issue_export=self.button(heading,'下载问题清单',self.export_issues)
        problems.addLayout(heading)
        self.problem_table=QTableWidget(0,4)
        self.problem_table.setHorizontalHeaderLabels(['检查阶段 / 对象','状态','具体问题或缺项','需要补充或核对'])
        self.problem_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.problem_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.problem_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.problem_table.setWordWrap(False)
        self.problem_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.problem_table.setAlternatingRowColors(True)
        self.problem_table.verticalHeader().hide()
        self.problem_table.verticalHeader().setDefaultSectionSize(41)
        columns=self.problem_table.horizontalHeader()
        columns.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        columns.setSectionResizeMode(1,QHeaderView.ResizeMode.Fixed)
        self.problem_table.setColumnWidth(1,122)
        self.problem_table.currentCellChanged.connect(lambda row,*_:self.show_issue_detail(row))
        problems.addWidget(self.problem_table,1)
        self.issue_detail=page()
        self.issue_detail.setMaximumHeight(180)
        self.issue_detail.setAccessibleName('所选问题详情')
        self.issue_detail.hide()
        problems.addWidget(self.issue_detail)
        problems.addStretch(1)
        self.drawer.add_page(self.issue_details)

        self.tabs=QTabWidget()
        self.tabs.setObjectName('workspaceTabs')
        root.addWidget(self.tabs,1)

        scan=QWidget()
        scanbox=QVBoxLayout(scan)
        input_card=QFrame()
        input_card.setObjectName('inputCard')
        card_shadow(input_card)
        inputs=QVBoxLayout(input_card)
        inputs.setContentsMargins(19,14,19,15)
        inputs.setSpacing(8)
        input_title=QLabel('本地数据')
        input_title.setObjectName('sectionTitle')
        inputs.addWidget(input_title)
        line=QHBoxLayout()
        line.setSpacing(8)
        self.path=QLineEdit()
        self.path.setAccessibleName('本地数据路径')
        self.path.setPlaceholderText('输入或拖入文件、文件夹或压缩包')
        line.addWidget(self.path,1)
        self.button(line,'选择文件',self.browse_file)
        self.button(line,'选择文件夹',self.browse_folder)
        self.model_button=self.button(line,'选择目标模型',self.choose_decision_model)
        self.model_button.setObjectName('targetModelButton')
        self.conversion_only=QCheckBox('仅转换（不融合、不搜索）')
        self.conversion_only.setToolTip('按所选模型的现有组件契约转换；关键单位、时间和坐标必须具备，不补造完整工程。')
        self.conversion_only.toggled.connect(self.change_conversion_mode)
        line.addWidget(self.conversion_only)
        self.setAcceptDrops(True)
        inputs.addLayout(line)
        connection=QHBoxLayout()
        self.api_editor=QWidget()
        editor_row=QHBoxLayout(self.api_editor)
        editor_row.setContentsMargins(0,0,0,0)
        editor_row.setSpacing(8)
        ai_icon=QLabel('✦')
        ai_icon.setObjectName('apiIcon')
        editor_row.addWidget(ai_icon)
        self.api_key=QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setAccessibleName('DeepSeek API Key')
        self.api_key.setPlaceholderText('请输入DeepSeek API Key')
        self.api_key.setMinimumWidth(235)
        self.api_key.setToolTip('已设置 DEEPSEEK_API_KEY 时，可以留空验证环境变量中的密钥。')
        editor_row.addWidget(self.api_key,1)
        self.api_connect=self.button(editor_row,'连接',self.connect_api,primary=True)
        self.api_connect.setObjectName('apiConnect')
        self.api_cancel=self.button(editor_row,'取消',self.cancel_api_edit)
        self.api_cancel.hide()
        connection.addWidget(self.api_editor)
        self.api_badge=self.button(connection,'🔑 AI 辅助已连接',self.edit_api_key)
        self.api_badge.setObjectName('apiBadge')
        self.api_badge.setToolTip('点击更换密钥；验证后安全保存在Windows凭据管理器')
        self.api_badge.hide()
        self.api_status=QLabel()
        self.api_status.setObjectName('apiStatus')
        self.api_status.setTextFormat(Qt.TextFormat.PlainText)
        self.api_status.setWordWrap(True)
        connection.addWidget(self.api_status,1)
        inputs.addLayout(connection)
        self.target_grid_row=QWidget()
        target_layout=QHBoxLayout(self.target_grid_row)
        target_layout.setContentsMargins(0,0,0,0)
        target_layout.addWidget(QLabel('目标网格间距（纬度,经度；度）'))
        self.target_grid_input=QLineEdit()
        self.target_grid_input.setPlaceholderText('可选，例如 0.1,0.1；填写后作为硬性输出要求')
        self.target_grid_input.textChanged.connect(self.reset_presentation)
        self.target_grid_input.textChanged.connect(self.reset_target)
        target_layout.addWidget(self.target_grid_input,1)
        inputs.addWidget(self.target_grid_row)
        self.target_grid_row.hide()
        self.target_time_row=QWidget()
        time_target_layout=QHBoxLayout(self.target_time_row)
        time_target_layout.setContentsMargins(0,0,0,0)
        time_target_layout.addWidget(QLabel('目标时间分辨率'))
        self.target_time_input=QComboBox()
        self.target_time_input.setEditable(True)
        self.target_time_input.addItems(['','1h','3h','6h','12h','1D','7D','1ME'])
        if self.target_time_input.lineEdit() is not None:
            self.target_time_input.lineEdit().setPlaceholderText('可选；留空按数据类型自动推荐，例如 1h、6h、1D、1ME')
        self.target_time_input.currentTextChanged.connect(self.reset_presentation)
        self.target_time_input.currentTextChanged.connect(self.reset_target)
        time_target_layout.addWidget(self.target_time_input,1)
        inputs.addWidget(self.target_time_row)
        self.target_time_row.hide()
        self.target_fmt_row=QWidget()
        fmt_target_layout=QHBoxLayout(self.target_fmt_row)
        fmt_target_layout.setContentsMargins(0,0,0,0)
        fmt_target_layout.addWidget(QLabel('目标输出格式'))
        self.target_fmt_input=QComboBox()
        self.target_fmt_input.addItem('自动（按路由默认 NetCDF / 模型原生）','')
        for fmt_name in ('NetCDF','GeoTIFF','CSV','TSV','Parquet','Excel','JSON','HDF5-NetCDF'):
            self.target_fmt_input.addItem(fmt_name,fmt_name)
        self.target_fmt_input.currentIndexChanged.connect(self.reset_presentation)
        self.target_fmt_input.currentIndexChanged.connect(self.reset_target)
        fmt_target_layout.addWidget(self.target_fmt_input,1)
        self.dynamic_regime_check=QCheckBox('启用动态条件分群三方对照（DeepSeek + 诚实剪枝）')
        self.dynamic_regime_check.setChecked(True)
        fmt_target_layout.addWidget(self.dynamic_regime_check)
        inputs.addWidget(self.target_fmt_row)
        self.target_fmt_row.hide()
        scanbox.addWidget(input_card)
        hint=QLabel('选择本地数据与目标模型，平台将评估并生成处理方案。')
        hint.setObjectName('inputHint')
        hint.setWordWrap(True)
        scanbox.addWidget(hint)

        self.workflow_stack=QStackedWidget()
        scanbox.addWidget(self.workflow_stack,1)
        self.empty_state=QWidget()
        empty=QVBoxLayout(self.empty_state)
        empty.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        empty.addStretch(1)
        illustration=EmptyDataIllustration()
        empty.addWidget(illustration,0,Qt.AlignmentFlag.AlignHCenter)
        empty.addSpacing(6)
        empty_title=QLabel('等待数据输入')
        empty_title.setObjectName('emptyTitle')
        empty.addWidget(empty_title,0,Qt.AlignmentFlag.AlignHCenter)
        empty_note=QLabel('点击下方按钮开始智能分析。')
        empty_note.setObjectName('emptyNote')
        empty.addWidget(empty_note,0,Qt.AlignmentFlag.AlignHCenter)
        empty.addStretch(1)
        self.workflow_stack.addWidget(self.empty_state)

        self.workflow_overview=QWidget()
        overview=QVBoxLayout(self.workflow_overview)
        overview.setContentsMargins(2,12,2,4)
        evidence_frame=QFrame()
        evidence_frame.setObjectName('inputCard')
        card_shadow(evidence_frame)
        evidence_box=QVBoxLayout(evidence_frame)
        evidence_box.setContentsMargins(18,15,18,15)
        evidence_box.addWidget(QLabel('处理概览',objectName='sectionTitle'))
        self.workflow_status=QLabel()
        self.workflow_status.setObjectName('workflowConclusion')
        self.workflow_status.setTextFormat(Qt.TextFormat.PlainText)
        self.workflow_status.setWordWrap(True)
        evidence_box.addWidget(self.workflow_status)
        self.workflow_steps=LiveTimeline(self.ui)
        self.workflow_steps.setAccessibleName('正在执行的文件检查与处理步骤')
        self.workflow_steps.document().setMaximumBlockCount(12)
        self.workflow_steps.setMaximumHeight(180)
        self.workflow_steps.hide()
        evidence_box.addWidget(self.workflow_steps)
        overview.addWidget(evidence_frame)
        overview.addStretch(1)
        self.processing_illustration=EmptyDataIllustration()
        self.processing_illustration.setObjectName('processingIllustration')
        self.processing_illustration.hide()
        overview.addWidget(self.processing_illustration,0,Qt.AlignmentFlag.AlignHCenter)
        overview.addStretch(1)
        self.workflow_stack.addWidget(self.workflow_overview)

        self.workflow_log=LiveTimeline(self.ui)
        self.drawer.add_page(self.workflow_log)
        self.audit_panel=QWidget()
        auditbox=QVBoxLayout(self.audit_panel)
        split=QSplitter()
        self.detail=page()
        self.detail.setPlaceholderText("本地扫描结果与双重核验结果")
        self.decision_json=QPlainTextEdit()
        self.decision_json.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.decision_json.setPlaceholderText("这里会显示可编辑的脱敏 JSON。请勿填写真实数值、路径、敏感字段名或工程原文。")
        self.local_explanation=page()
        self.local_explanation.setPlainText("选好数据和目标模型后点击「开始自动处理」，这里展示检查结果与依据。")
        self.send_explanation=page()
        for title,explanation,raw in [
            ("本地证据与决策结果",self.local_explanation,self.detail),
            ("待发送给 DeepSeek",self.send_explanation,self.decision_json),
        ]:
            panel=QWidget()
            box=QVBoxLayout(panel)
            box.setContentsMargins(0,0,0,0)
            box.addWidget(QLabel(title))
            views=QTabWidget()
            views.addTab(explanation,"文字说明")
            if raw is self.detail:
                views.addTab(raw,"原始 JSON")
            else:
                requests=QTabWidget()
                requests.addTab(raw,"融合判断 · 可编辑")
                self.decision_batch_json=page()
                self.decision_batch_index=self.add_batch_view(requests,self.decision_batch_json,"融合判断 · 实际分批")
                self.recommend_json=page()
                self.recommend_json.setPlaceholderText('终审通过后显示最终推荐。')
                self.recommend_batch_index=self.add_batch_view(requests,self.recommend_json,"算法推荐 · 终审结果")
                views.addTab(requests,"查看待发 JSON")
            box.addWidget(views,1)
            split.addWidget(panel)
        split.setSizes([550,550])
        auditbox.addWidget(split,1)
        live_check = QPushButton("联机自检（合成数据）")
        live_check.clicked.connect(lambda: self.safe(self.check_deepseek_connection))
        auditbox.addWidget(live_check)
        self.drawer.add_page(self.audit_panel)
        action_bar=QWidget()
        actions=QHBoxLayout(action_bar)
        actions.setContentsMargins(0,0,0,0)
        self.scan_button=self.button(actions,"扫描数据",self.scan_now,primary=True)
        actions.addStretch(1)
        self.start_button=self.button(actions,"开始自动处理",self.start_workflow,primary=True)
        self.start_button.setObjectName('startPill')
        self.start_button.setToolTip('使用线上连接时，DeepSeek 会收到脱敏摘要和少量样例。')
        card_shadow(self.start_button,primary=True)
        self.decision_send=self.button(actions,"确认发送",self.send_decision,primary=True)
        self.ai_advice_button=self.button(actions,"查看算法方案",lambda:self.tabs.setCurrentIndex(1))
        self.ai_advice_button.setToolTip("查看推荐理由、勾选方案，再确认继续处理")
        self.scan_button.hide()
        self.decision_send.hide()
        self.ai_advice_button.hide()
        actions.addStretch(1)
        scanbox.addWidget(action_bar)
        self.tabs.addTab(scan,"1  数据与任务")

        plan=QWidget(self)
        plan.hide()
        planbox=QVBoxLayout(plan)
        self.table=QTableWidget(0,4)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(["使用","文件 / 成员","格式","来源角色"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0,50)
        self.table.setColumnWidth(1,390)
        self.table.setColumnWidth(2,82)
        self.table.setMaximumHeight(140)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        planbox.addWidget(self.table)
        nav=QHBoxLayout()
        self.button(nav,"上一页",lambda:self.paginate(-1))
        self.page_label=QLabel()
        nav.addWidget(self.page_label)
        self.button(nav,"下一页",lambda:self.paginate(1))
        self.show_all=QCheckBox("显示全部成员")
        self.show_all.toggled.connect(self.filter_members)
        nav.addWidget(self.show_all)
        nav.addStretch()
        planbox.addLayout(nav)
        form=QFormLayout()
        form.setVerticalSpacing(5)
        form.setHorizontalSpacing(14)
        self.mode=QComboBox()
        for label,key in [("直接使用 / 格式转换","convert"),("空间融合与变异寻优","fusion"),("CMAQ / CAMx 工程原生转换","native")]:
            self.mode.addItem(label,key)
        self.model=QComboBox()
        self.model.addItem("通用交换数据",None)
        for k,p in self.profiles.items(): self.model.addItem(p["name"],k)
        self.role=QComboBox()
        self.fmt=QComboBox()
        self.fmt.addItems(s.EXPORTS)
        self.variable=QLineEdit()
        self.unit=QLineEdit()
        self.temporal=QComboBox()
        self.temporal.addItems(["","instantaneous","mean","accumulation"])
        self.purpose=QLineEdit()
        self.purpose.setPlaceholderText("融合时填写用途，仅保存在本机")
        self.config=QLineEdit()
        self.config.setPlaceholderText("原生转换配置：本地 JSON 文件路径")
        self.config.setToolTip(
            'CMAQ/CAMx 网格排放配置使用 mode="gridded_emissions"。要授权算法链试跑，请在本地 JSON 中加入 '
            'field_workflow 对象，设置 model_preprocessing=true、variable（kg 网格总量字段）和 '
            'operations（如 ["v5.emiproc_spatial"]）。若选 v5.emiproc_temporal，另需 UTC 的 '
            'daily_total_date、time_basis="UTC" 和 24 个和为 1 的逐小时分配比例 ratios。'
            '勾选一个 primary，并将目标网格或时间轴文件标为 target，然后深读核验。')
        for label,w in [("处理方式",self.mode),("目标模型",self.model),("输入类别",self.role),("输出格式",self.fmt),
                        ("字段（模型映射后可自动选择）",self.variable),("融合物理单位",self.unit),
                        ("融合时间语义",self.temporal),("融合用途",self.purpose),("工程配置",self.config)]:
            form.addRow(label,w)
        planbox.addLayout(form)
        actions=QHBoxLayout()
        self.button(actions,"查看轻扫建议",self.show_suggestions)
        self.button(actions,"深读所选并核验",self.check_now, primary=True)
        self.button(actions,"生成 DeepSeek 规划预览",lambda:self.make_preview("plan"))
        planbox.addLayout(actions)
        self.local=page()
        self.local.setPlaceholderText("本地建议和核验结果会显示在这里。")
        planbox.addWidget(self.local,1)
        recommend=QWidget()
        recbox=QVBoxLayout(recommend)
        recbox.addWidget(self.problem_panel)
        self.recommendation_checks=[]
        cards=QScrollArea()
        cards.setWidgetResizable(True)
        cards.setFrameShape(QFrame.Shape.NoFrame)
        card_panel=QWidget()
        card_panel.setObjectName('recommendationPanel')
        card_panel.setStyleSheet('QWidget#recommendationPanel { background:#f0f7f4; }')
        self.recommend_cards=QVBoxLayout(card_panel)
        self.recommend_cards.setContentsMargins(0,0,6,0)
        self.recommend_cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        cards.setWidget(card_panel)
        self.recommendation_cards_view=cards
        self.recommendation_details=QWidget()
        self.recommendation_details.setObjectName('recommendationPanel')
        self.recommendation_details.setStyleSheet('QWidget#recommendationPanel { background:#f0f7f4; }')
        self.recommendation_detail_cards=QVBoxLayout(self.recommendation_details)
        self.recommendation_detail_cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.recommendation_details_view=QScrollArea()
        self.recommendation_details_view.setWidgetResizable(True)
        self.recommendation_details_view.setFrameShape(QFrame.Shape.NoFrame)
        self.recommendation_details_view.setWidget(self.recommendation_details)
        self.drawer.add_page(self.recommendation_details_view)
        self.recommendation_status=QLabel("点击首页「开始自动处理」后，此处自动显示处理方案及理由。")
        self.recommendation_status.setWordWrap(True)
        self.recommendation_status.setTextFormat(Qt.TextFormat.PlainText)
        recbox.addWidget(self.recommendation_status)
        recbox.addWidget(cards,1)
        self.wrf_nomination_view=page()
        self.wrf_nomination_view.hide()
        recbox.addWidget(self.wrf_nomination_view,1)
        recactions=QHBoxLayout()
        self.recommendation_details_button=self.button(recactions,'查看检查详情',self.open_recommendation_details)
        self.recommendation_details_button.hide()
        recactions.addStretch()
        self.replay_button=self.button(recactions,"复验冻结网格方案",self.replay_grid)
        self.replay_button.setToolTip("载入原分块执行记录，逐块回读并比对全量摘要。此操作不重新搜索或评定精度。")
        self.search_button=self.button(recactions,"继续处理",self.continue_recommendations,primary=True)
        recbox.addLayout(recactions)
        self.tabs.addTab(recommend,"2  处理依据与方案")

        ai=QWidget(self)
        ai.hide()
        aibox=QVBoxLayout(ai)
        aibox.addWidget(QLabel("上方是将发送的实际 JSON 请求体。只有点击审核发送后才调用线上服务。"))
        self.body=page()
        self.advice=page()
        self.body.setPlaceholderText("生成预览后，在此检查实际待发送的 JSON。")
        self.advice.setPlaceholderText("审核发送后，AI 建议或复核理由会显示在这里。")
        ai_split=QSplitter(Qt.Orientation.Vertical)
        ai_split.addWidget(self.body)
        ai_split.addWidget(self.advice)
        aibox.addWidget(ai_split,1)
        buttons=QHBoxLayout()
        self.mock=QCheckBox("使用模拟回复（不联网）")
        buttons.addWidget(self.mock)
        self.button(buttons,"已审核，发送当前预览",self.send_now, primary=True)
        aibox.addLayout(buttons)
        self.review_page=ai

        result=QWidget()
        rbox=QVBoxLayout(result)
        self.alg=QLineEdit()
        self.alg.setPlaceholderText("逗号分隔，填写要确认的 AI 推荐算法编号；留空用原版初始化")
        rbox.addWidget(self.alg)
        row=QHBoxLayout()
        self.execute_button=self.button(row,"确认并执行本地处理",self.execute_now,primary=True)
        self.regime_button=self.button(row,"动态条件分群三方对照",self.run_dynamic_regime_tool)
        rbox.addLayout(row)
        self.result_cards=ResultCards(self.ui)
        rbox.addWidget(self.result_cards,1)
        choice=QHBoxLayout()
        self.candidate_label=QLabel('其他已验证方案（可选）')
        choice.addWidget(self.candidate_label)
        self.candidate_select=QComboBox()
        self.candidate_select.setAccessibleName('其他已验证方案')
        self.candidate_label.setBuddy(self.candidate_select)
        self.candidate_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.candidate_select.setMinimumWidth(280)
        choice.addWidget(self.candidate_select,1)
        self.candidate_export=self.button(choice,'导出所选方案数据产品',self.export_candidate_now)
        rbox.addLayout(choice)
        self.candidate_note=QLabel()
        self.candidate_note.setWordWrap(True)
        self.candidate_note.setTextFormat(Qt.TextFormat.PlainText)
        rbox.addWidget(self.candidate_note)
        self.candidate_select.currentIndexChanged.connect(self.candidate_changed)
        self.set_candidate_options(None)
        rbox.addSpacing(7)
        footer=QHBoxLayout()
        footer.setContentsMargins(2, 0, 2, 7)
        footer.setSpacing(13)
        footer.addWidget(self.result_cards.output_check,1)
        self.export_button=self.button(footer,"下载结果与检查记录",self.export_now,primary=True)
        rbox.addLayout(footer)
        self.tabs.addTab(result,"3  结果与下载")
        # Keep the overview and read-only drawers usable while preventing edits
        # that could invalidate the input or change the active workflow stage.
        self.busy_controls=(input_card,action_bar,self.tabs.tabBar(),recommend,result,
                            plan,self.review_page,self.audit_panel,issue_export)
        self.model.currentIndexChanged.connect(self.model_changed)
        for widget in (self.mode,self.role,self.fmt,self.temporal):
            widget.currentIndexChanged.connect(self.reset_target)
        for widget in (self.variable,self.unit,self.config,self.purpose):
            widget.textChanged.connect(self.reset_target)
        self.mock.toggled.connect(self.reset_target)
        self.mock.toggled.connect(self.decision_edited)
        self.path.textChanged.connect(self.reset_presentation)
        self.path.textChanged.connect(self.reset_path)
        self.table.itemChanged.connect(self.selection_changed)
        self.decision_json.textChanged.connect(self.decision_edited)
        self.api_key.textChanged.connect(lambda _:self.restore_api_status())
        self.api_key.returnPressed.connect(lambda:self.safe(self.connect_api))
        self.mock.toggled.connect(self.restore_api_status)
        for panel in (scanbox,planbox,aibox,rbox,recbox):
            panel.setContentsMargins(13,12,13,12)
            panel.setSpacing(9)
        utilities=QWidget()
        utility_row=QHBoxLayout(utilities)
        utility_row.setContentsMargins(0,3,9,3)
        utility_row.setSpacing(10)
        self.log_button=LogTrigger(self.ui)
        self.log_button.clicked.connect(self.open_logs)
        utility_row.addWidget(self.log_button)
        self.statusBar().addPermanentWidget(utilities)
        self.statusBar().setSizeGripEnabled(False)
        self.setStyleSheet(STYLE)
        self.statusBar().showMessage("就绪 · 请选择本地数据")
        self.reset_path()
        self.restore_api_status()
        if self.saved_api_key:
            self.api_editor.hide();self.api_badge.show()
        cleanup=self.startup_cleanup
        if cleanup['removed'] or cleanup['failures']:
            self.log_event(f"启动清理：回收 {cleanup['released_bytes']} 字节；{len(cleanup['failures'])} 项保留待核验，未动原始输入。")

        self.local_explanation.setProperty("_ui_prose", True)
        self.apply_language()

    def toggle_language(self):
        self.ui.toggle()
        self.apply_language()

    def apply_language(self):
        # Retain the active job, editable requests, user data and selection IDs.
        self.language_button.setText("中文" if self.ui.en else "English")
        switch = "Switch to Chinese" if self.ui.en else "切换到英文"
        self.language_button.setAccessibleName(switch)
        self.language_button.setToolTip(switch)
        self.ui.refresh(self)
        self.ui.table(self.table)
        self.ui.table(self.problem_table, issues=True)
        for combo in (self.mode, self.model, self.target_fmt_input, self.candidate_select, *self.batch_state):
            self.ui.combo(combo)
        self.candidate_select.setToolTip(self.candidate_select.currentText())
        for log in (self.workflow_steps, self.workflow_log):
            log.retranslate()
        bar = self.statusBar()
        if bar.currentMessage():
            self.ui.status(bar, self.ui.source(bar, "status", bar.currentMessage()))

    def button(self,layout,label,fn,*,primary=False):
        b=QPushButton(label)
        b.setProperty("primary",primary)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda:self.safe(fn))
        layout.addWidget(b)
        return b

    def safe(self,fn):
        try: fn()
        except Exception as exc: self.error(exc)

    def open_technical(self):
        self.drawer.open_page('技术记录',self.audit_panel,self.technical_toggle)

    def effective_api_key(self):
        return self.connected_api_key or os.environ.get('DEEPSEEK_API_KEY','').strip() or self.saved_api_key

    def restore_api_status(self,*_):
        message='模拟模式 · 按任务执行时不联网' if self.mock.isChecked() else ''
        if not message and not self.connected_api_key and self.effective_api_key():
            message='已读取本机配置，可直接开始；联网时检查密钥有效性。'
        if not message and self.connected_api_key:
            message=self.credential_notice or '密钥已安全记住，下次打开无需重复输入。'
        if self.saved_api_key and not self.connected_api_key:
            self.ui.text(self.api_badge, '🔑 已记住 DeepSeek 密钥')
        self.ui.text(self.api_status, message)

    def edit_api_key(self):
        self.api_badge.hide()
        self.api_editor.show()
        self.ui.text(self.api_connect, '保存' if self.connected_api_key else '连接')
        self.api_cancel.setVisible(bool(self.connected_api_key))
        self.api_key.setFocus()

    def cancel_api_edit(self):
        self.api_editor.hide()
        self.api_key.clear()
        self.api_badge.show()
        self.api_badge.setFocus()
        self.restore_api_status()

    def connect_api(self):
        if self.thread is not None:
            return
        draft=self.api_key.text().strip()
        key=draft or self.effective_api_key()
        if not key:
            self.ui.text(self.api_status, '请填写 DeepSeek API Key。')
            self.api_key.setFocus()
            return
        self.ui.text(self.api_status, '正在验证连接…')

        def verify(_):
            try:
                s.verify_api_key(key)
            except ValueError as error:
                return str(error)
            return None

        def finish(message):
            if message:
                self.ui.status(self.statusBar(), 'DeepSeek 连接未通过')
                self.ui.text(self.api_status, message)
                self.api_key.setFocus()
                return
            self.connected_api_key=key
            from ecodata.core import credentials
            try:
                credentials.save(key)
                self.saved_api_key=key
                self.credential_notice=''
            except OSError as exc:
                self.credential_notice=str(exc)+'；本次连接仍可使用。'
            self.ui.text(self.api_badge, '🔑 AI 辅助已连接')
            self.clear_batch_replies()
            self.cancel_api_edit()
            self.ui.status(self.statusBar(), 'DeepSeek 密钥验证成功')

        self.work(verify,finish)

    def open_issues(self):
        self.drawer.open_page('数据问题与待核实事项',self.issue_details,self.issue_button)

    def open_logs(self):
        self.drawer.open_page('实时推演日志',self.workflow_log,self.log_button,width=500)

    def show_issue_detail(self,index):
        if not 0<=index<len(self.current_issues):
            self.issue_detail.clear()
            self.issue_detail.hide()
            return
        row=self.current_issues[index]
        details=f"{row['stage']} / {row['target']}\n\n问题：{row['problem']}\n建议处理：{row['action']}"
        if row.get('source_paths'):
            details+='\n\n来源文件：\n'+'\n'.join(row['source_paths'])
        self.ui.plain(self.issue_detail, details)
        self.issue_detail.show()

    def error(self,exc):
        from . import issues
        self.present_issues([*self.current_issues,*issues.exception(exc)])
        if isinstance(exc,json.JSONDecodeError):
            self.detail.appendPlainText('结构化资料解析失败：'+str(exc))
            exc=ValueError('结构化资料格式不完整，已暂停；详细原因可在技术记录中查看，未冒充处理成功。')
        self.auto_run=False
        self.auto_phase=None
        self.report_milestone('本次操作未完成，请到第二步「处理依据与方案」查看待核实事项。')
        self.log_event('需要处理：'+str(exc),assistant=True)
        self.ui.status(self.statusBar(), "操作未完成")
        self.recommendation_review_busy=False
        self.refresh_recommendation_action()

    def present_issues(self,rows):
        from .issues import unique,bind_sources
        previous_count=len(self.current_issues)
        self.current_issues=bind_sources(unique(rows),getattr(self,'candidates',{}),getattr(self,'scan',None))
        self.problem_table.clearSelection()
        self.problem_table.setCurrentCell(-1,-1)
        self.show_issue_detail(-1)
        self.problem_table.setRowCount(len(self.current_issues))
        for number,row in enumerate(self.current_issues):
            for col,value in enumerate((row['stage']+' / '+row['target'],row['status'],row['problem'],row['action'])):
                cell=QTableWidgetItem(value if col!=1 else '')
                cell.setToolTip(value+('\n'+'\n'.join(row.get('source_paths',[])) if col==0 else ''))
                if col==1:
                    cell.setData(Qt.ItemDataRole.AccessibleTextRole,value)
                self.problem_table.setItem(number,col,cell)
            status=row['status']
            badge=QLabel(status)
            badge.setTextFormat(Qt.TextFormat.PlainText)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setObjectName('issueBadge')
            badge.setProperty('severe',any(word in status for word in ('失败','严重','未通过','阻断')))
            badge.setToolTip(status)
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            badge_cell=QWidget()
            badge_cell.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            badge_box=QHBoxLayout(badge_cell)
            badge_box.setContentsMargins(6,4,6,4)
            badge_box.addWidget(badge)
            self.problem_table.setCellWidget(number,1,badge_cell)
        if self.ui.en:
            self.ui.table(self.problem_table, issues=True)
            self.ui.refresh(self.problem_table)
        count=len(self.current_issues)
        table=self.problem_table
        rows_height=table.verticalHeader().defaultSectionSize()*min(max(count,1),10)
        table.setMaximumHeight(table.horizontalHeader().sizeHint().height()+rows_height+6)
        skipped=sum(row.get('status')=='已自动跳过' for row in self.current_issues)
        pending=count-skipped
        self.ui.text(self.problem_title, f'{pending} 项待核实；{skipped} 项不适用建议已自动跳过，不阻塞其他合法步骤。' if skipped else f'检测到 {count} 项数据或处理条件待核实，可能影响结果。')
        self.ui.text(self.issue_count, f'{pending} 项待核实 · {skipped} 项已跳过 · 点击查看详情' if skipped else f'{count} 项待核实 · 点击任意一行查看详情')
        self.problem_panel.setVisible(bool(count) and self.tabs.currentIndex()!=1)
        if not count and self.drawer.pages.currentWidget() is self.issue_details:
            self.drawer.hide()
        if self.current_issues:
            if count!=previous_count:
                self.log_event(f'有 {pending} 项待核实、{skipped} 项自动跳过；其他合法步骤可继续。',assistant=True)
            (Path(self.task.name)/'current_issues.json').write_text(s.dump(self.current_issues),encoding='utf8')
        if self.tabs.currentIndex()==1:
            self.refresh_recommendation_action()

    def download_destination(self,path):
        from ecodata.core.temporary import scratch_root
        destination=Path(path).resolve()
        if destination.is_relative_to(scratch_root().resolve()):
            raise ValueError('这里是平台临时工作目录，请将结果保存到个人目录。')
        return destination

    def export_issues(self):
        if not self.current_issues:return
        path=QFileDialog.getSaveFileName(self,self.ui.tr('保存具体问题与缺项清单'),self.ui.tr('模拟技术引擎-问题清单.json'),'JSON (*.json)')[0]
        if path:
            target=self.download_destination(path)
            source=self.path.text().strip().strip('"')
            if source:
                original=Path(source).resolve()
                if target==original or original.is_dir() and target.is_relative_to(original):
                    raise ValueError('问题清单不能覆盖原始输入或写入本次原始数据目录，请另选保存位置。')
            target.write_text(s.dump(dict(issues=self.current_issues)),encoding='utf8')
            self.ui.status(self.statusBar(), '已保存问题清单')

    def work(self,fn,then,*,feedback=None,experiment_model=None):
        if self.thread is not None: return
        self.running_experiment_model = experiment_model
        for widget in self.busy_controls:
            widget.setEnabled(False)
        self.ui.status(self.statusBar(), "正在处理…")
        self.log_button.set_state('busy')
        self.thread=QThread()
        self.job=Job(fn,with_feedback=feedback is not None)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.done.connect(self.receive,Qt.ConnectionType.QueuedConnection)
        self.callback=then
        self.job.progress.connect(self.show_progress)
        self.feedback_callback=feedback
        if feedback is not None:
            self.job.batch_feedback.connect(self.receive_batch_feedback,Qt.ConnectionType.QueuedConnection)
        self.thread.finished.connect(self.job.deleteLater)
        self.thread.start()

    @Slot(object)
    def receive_batch_feedback(self,event):
        if self.feedback_callback is not None:
            self.feedback_callback(event)

    @Slot(object,object)
    def receive(self,value,error):
        self.thread.quit()
        self.thread.wait()
        self.thread.deleteLater()
        self.thread=None
        self.job=None
        for widget in self.busy_controls:
            widget.setEnabled(True)
        if error is not None:
            if self.running_experiment_model:
                self.archive_experiment({}, self.running_experiment_model, error=error)
            self.recommendation_review_busy=False
            if self.wrf_nomination_running:
                self.wrf_nomination_running=False
                self.ui.text(self.recommendation_status, '小样本推荐流程未完成。')
                self.ui.append_progress(self.wrf_nomination_view, str(error))
                self.ui.text(self.search_button, '重新开始小样本推荐')
                self.search_button.setEnabled(True)
            if self.decision_model == "modflow6" and self.modflow_prepared:
                self.tabs.setCurrentIndex(1)
            elif self.tabs.currentIndex()==2 and self.result is None:
                self.result_cards.render_selection([dict(
                    title='转换未完成' if self.conversion_only.isChecked() else '本地处理未完成 · 未选出算法',
                    reason='尚未生成通过核验的转换产品，请查看具体缺项。' if self.conversion_only.isChecked() else '本次没有可用评分。请到第二步「处理依据与方案」查看失败原因。')])
            self.error(error)
        else:
            self.ui.status(self.statusBar(), "操作完成")
            self.safe(lambda:self.callback(value))
        self.sync_log_state()

    def reset_path(self,*_):
        self.auto_run=False
        self.auto_phase=None
        self.scan=None
        self.selected={}
        self.page_number=0
        self.reset_target()
        self.table.setRowCount(0)
        self.detail.clear()
        self.ui.plain(self.local_explanation, "点击「开始自动处理」后，DS按需检查数据，平台展示判断依据。")
        self.decision_json.clear()
        self.candidates={}
        self.gated={}
        self.refresh_decision_send()
        self.page_label.clear()

    def reset_target(self,*_):
        self.modflow_prepared=None
        self.modflow_solve=None
        if self.scan is not None:
            self.scan.pop("_model_preprocessing_permission", None)
        self.present_issues([])
        self.set_candidate_options(None)
        self.original_recommendation_allowed=False
        self.checked_decisions=[]
        self.selected_recommendations=[]
        self.recommendation_rows=[]
        self.recommendation_review_busy=False
        self.set_batch_view(self.recommend_batch_index,[])
        self.ui.hint(self.recommend_json, '终审通过后显示最终推荐。')
        self.clear_recommendation_cards()
        self.wrf_nomination_running=False
        self.wrf_starting_options=None
        self.wrf_nomination_view.clear()
        self.wrf_nomination_view.hide()
        self.ui.text(self.search_button, '继续处理')
        self.ui.text(self.recommendation_status, "点击首页「开始自动处理」后，此处自动显示处理方案及理由。")
        self.ai_advice_button.setEnabled(False)
        self.search_button.setEnabled(False)
        self.engineering_continuation=False
        self.ui.text(self.execute_button, "确认并执行本地处理")
        if self.run_temp is not None:
            self.run_temp.cleanup()
            self.run_temp=None
        self.prepared=self.approved=self.plan_reply=self.review_reply=self.result=None
        self.config_fingerprint=None
        self.body.clear()
        self.advice.clear()
        self.local.clear()
        self.result_cards.reset()
        self.export_button.setEnabled(False)
        self.alg.hide()
        self.execute_button.hide()
        self.alg.clear()

    def model_changed(self,*_):
        self.role.clear()
        p=self.profile()
        if p: self.role.addItems([r["name"] for r in p["inputs"]])
        self.reset_target()

    def profile(self):
        return self.profiles.get(self.model.currentData())

    def browse_file(self):
        path=QFileDialog.getOpenFileName(self,self.ui.tr("选择数据或工程压缩包"))[0]
        if path:self.path.setText(path)

    def browse_folder(self):
        path=QFileDialog.getExistingDirectory(self,self.ui.tr("选择数据与工程所在文件夹"))
        if path:self.path.setText(path)

    def reset_presentation(self,*_):
        self.workflow_status.clear()
        self.workflow_steps.clear()
        self.workflow_steps.hide()
        self.workflow_log.clear()
        self.ui.tip(self.log_button, '打开实时推演日志')
        self.sync_log_state()
        self.workflow_stack.setCurrentWidget(self.empty_state)

    def sync_log_state(self):
        state='busy' if self.thread is not None or self.auto_run else (
            'idle' if self.workflow_log.document().isEmpty() else 'ready')
        self.log_button.set_state(state)
        self.processing_illustration.setVisible(self.auto_run)
        self.processing_illustration.set_running(self.auto_run)

    def log_event(self,message,*,assistant=False,algorithm=False):
        timestamp=datetime.now().strftime('%H:%M:%S')
        category='ai' if assistant else 'algorithm' if algorithm else 'system'
        self.workflow_log.append_entry(timestamp,message,category)
        if self.auto_run and self.tabs.currentIndex()==0:
            self.workflow_steps.show()
            self.workflow_steps.append_entry(timestamp,message[:1000],category)
        self.sync_log_state()

    def record_step(self,step,detail):
        summary=f'{step} · {detail}'
        self.ui.tip(self.log_button, summary)
        self.log_event(summary,algorithm=step in {'处理方案','本地处理'})

    def report_milestone(self,message):
        self.workflow_stack.setCurrentWidget(self.workflow_overview)
        self.ui.text(self.workflow_status, message)
        self.ui.tip(self.log_button, message)
        self.log_event(message)

    def show_progress(self,message):
        if self.auto_run and self.tabs.currentIndex()==0 and '已等待' not in message:
            self.ui.text(self.workflow_status, message[:300])
        self.log_event(message,assistant=any(term in message for term in ('DeepSeek','DS','AI','次尝试')),
            algorithm=any(term in message for term in ('RMSE','候选','寻优','算法','spatial.','融合')))
        if self.wrf_nomination_running:
            self.ui.append_progress(self.wrf_nomination_view, message)
        if self.tabs.currentIndex()==2:
            self.result_cards.append_progress(message)
        if '次尝试' in message:
            self.ui.append_progress(self.detail, message)

    def start_workflow(self):
        if self.thread is not None:return
        if not self.path.text().strip():
            self.browse_file()
            if not self.path.text().strip():return
        if self.decision_model is None:raise ValueError("请选择需要接收处理结果的目标模型")
        if self.decision_model == "modflow6":
            from .modflow6 import prepare
            path = self.path.text().strip().strip('"').strip("'")
            self.reset_presentation()
            self.reset_path()
            key = self.effective_api_key() if not self.mock.isChecked() else ""
            def inspect_grid(log):
                scan, metrics = self.scanner.scan(path, log, shallow=True)
                provider = s.prepared_graph_provider(key,log) if key else None
                return scan, metrics, prepare(scan, log, provider=provider)
            self.work(inspect_grid, self.show_modflow_scan)
            return
        if self.conversion_only.isChecked():
            if self.decision_model=='data_only':raise ValueError('仅转换需要选择目标模型；仅融合请选择仅数据处理')
            self.reset_presentation()
            self.record_step('读取输入','仅登记转换输入；不推荐融合算法、不启动搜索')
            self.report_milestone('正在准备仅转换任务…')
            path=self.path.text().strip().strip('"').strip("'")
            self.work(lambda log:self.scanner.scan(path,log,shallow=True),self.show_conversion_scan)
            return
        self.reset_presentation()
        self.auto_run=True
        self.auto_phase='index'
        self.record_step('读取输入','正在登记本地文件，准备按需检查')
        self.report_milestone('正在读取本地数据…')
        self.tabs.setCurrentIndex(0)
        self.scan_now()

    def continue_automatically(self,reply,checked):
        """UI chaining only: every recipe still comes from the shared checked plan."""
        from .issues import checks, inspection_checks, recommendation_checks
        from .release_gate import selectable
        problems = [*checks(checked, reply.get('failures', [])), *recommendation_checks(self.recommendation_rows)]
        self.present_issues(problems)
        self.auto_run=False
        self.auto_phase=None
        can_continue=any(selectable(row) and not row.get('advisory_only') for row in self.recommendation_rows)
        if reply.get('failures') and not (can_continue or self.original_background_ready()):
            inspection = inspection_checks(self.scan or {}, self.decision_model, reply)
            if inspection:
                self.present_issues([*problems, *inspection])
            self.report_milestone('部分检查未完成，请到第二步「处理依据与方案」查看待核实事项。')
            self.tabs.setCurrentIndex(1)
            return
        executable=[(row,check) for row,check in zip(self.recommendation_rows,self.recommendation_checks)
                    if check is not None and selectable(row) and not row.get('advisory_only')]
        if not executable:
            if self.component_confirmation_ready() or self.original_background_ready():
                self.search_button.setEnabled(True)
                self.tabs.setCurrentIndex(1)
                self.ui.text(self.recommendation_status, '已识别可继续核验的工程或组件；不适用建议已跳过，实际操作仍逐项检查最低必要条件，尚未标记融合或转换通过。')
                self.report_milestone('已识别组件转换方案，请确认后继续。')
                return
            inspection = inspection_checks(self.scan or {}, self.decision_model, reply)
            if inspection:
                self.present_issues([*problems, *inspection])
            if not self.current_issues:
                from .issues import item
                self.present_issues([item('算法匹配',None,'当前没有可执行方案，后台未提供具体缺项；不能判断是缺文件、元数据还是暂不支持。','查看处理依据与检查记录；此状态不证明数据损坏。')])
            self.report_milestone('已有算法候选，请查看核验结果和回退入口。' if self.recommendation_rows
                                  else '暂时没有可执行方案，尚未运行融合。')
            self.tabs.setCurrentIndex(1)
            return
        engineering=[row for row,_ in executable if row['steps'] and row['steps'][0].startswith('engineering.')]
        if engineering and len(engineering)!=len(executable):
            self.report_milestone('请在处理依据页选择整包工程或独立数据任务。')
            self.tabs.setCurrentIndex(1)
            return
        # A rejected advisory pair does not veto an independently bound project.
        # The existing public execution service still checks every actual task.
        self.update_task_checks(checked)
        if engineering and not self.original_recommendation_allowed:
            self.report_milestone('整包工程仍有未放行任务，请查看待核实事项。')
            self.tabs.setCurrentIndex(1)
            return
        for _,check in executable:check.setChecked(True)
        self.tabs.setCurrentIndex(1)
        self.report_milestone('自动检查已结束，请核对可继续的方案并点击「继续处理」。')

    def update_task_checks(self,checked):
        self.checked_decisions=[dict(row) for row in checked]
        native=(self.scan or {}).get('native_model_probes',{}).get(self.decision_model,{})
        self.original_recommendation_allowed=(bool(discovery.executable_checks(self.checked_decisions))
            or native.get('status') in {'project','declared'})

    def require_engineering_checks(self):
        self.update_task_checks(self.checked_decisions)
        if self.original_recommendation_allowed:return
        native=(self.scan or {}).get('native_model_probes',{}).get(self.decision_model,{})
        if native.get('status') in {'project','declared'}:
            # Advisory pair failures are not a global engineering veto. The
            # public native service independently checks every actual operation.
            self.log_event('部分建议已跳过或待核实；继续公共工程核验，仅执行契约通过的步骤，不代表融合已通过。')
            return
        blockers=discovery.blocking_checks(self.checked_decisions)
        details='；'.join(f"{row.get('candidate','任务')} / {row.get('action','检查')}：{row.get('reason') or row.get('status','未确认')}" for row in blockers[:5])
        error=ValueError('本次工程暂不能继续：'+(details or '没有当前数据的有效核验记录，请从首页重新开始检查。'))
        error.checked_decisions=self.checked_decisions
        raise error

    def dragEnterEvent(self,event):
        if self.thread is None and event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self,event):
        if self.thread is None and event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            self.path.setText(event.mimeData().urls()[0].toLocalFile())
            event.acceptProposedAction()

    def clear_batch_replies(self):
        self.batch_replies.clear()
        self.refresh_decision_send()

    def add_batch_view(self, tabs, editor, title):
        panel=QWidget()
        layout=QVBoxLayout(panel)
        selector=QComboBox()
        layout.addWidget(selector)
        feedback=page()
        feedback.setMaximumHeight(145)
        self.ui.hint(feedback, "本批回复会在这里自动显示。")
        self.batch_response[selector]=(feedback,{})
        editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(editor,1)
        layout.addWidget(feedback)
        self.batch_state[selector]=(editor, [])
        selector.currentIndexChanged.connect(lambda index:self.render_batch(selector,index))
        tabs.addTab(panel,title)
        return selector

    def set_batch_view(self, selector, batches):
        editor,_=self.batch_state[selector]
        entries=[]
        for index,batch in enumerate(batches,1):
            title=f"第 {index}/{len(batches)} 批 · {', '.join(batch.ids) or '工程上下文'}"
            if batch.blocked:
                title+=" · 超限"
            entries.append((title,batch))
        feedback,_=self.batch_response[selector]
        self.batch_response[selector]=(feedback,{})
        self.batch_state[selector]=(editor,entries)
        selector.blockSignals(True)
        selector.clear()
        selector.addItems([title for title,_ in entries])
        self.ui.combo(selector)
        selector.setEnabled(bool(entries))
        selector.blockSignals(False)
        self.render_batch(selector,selector.currentIndex())

    def render_batch(self, selector, index):
        editor,entries=self.batch_state[selector]
        feedback,replies=self.batch_response[selector]
        if index < 0:
            editor.clear()
            feedback.clear()
            return
        batch=entries[index][1]
        raw=batch.request.body.decode('utf8')
        try:
            raw=json.dumps(json.loads(raw),ensure_ascii=False,indent=2)
        except ValueError:
            pass
        editor.setPlainText(raw)
        editor.moveCursor(QTextCursor.MoveOperation.Start)
        feedback.setPlainText(replies.get(index,batch.blocked))

    def show_batch_reply(self, selector, event):
        index=event["batch"]-1
        _,entries=self.batch_state[selector]
        batch=event.get("request_batch")
        if batch is not None and index<=len(entries):
            phase={1:"文件分类",2:"完整资料判断",3:"集中追问回传",4:"算法推荐"}.get(event.get("phase"),"请求")
            title=f"{phase} · 第 {index+1} 批"
            if index==len(entries):
                entries.append((title,batch))
                selector.addItem(title)
                selector.setEnabled(True)
            else:
                entries[index]=(title,batch)
                selector.setItemText(index,title)
                if selector.currentIndex()==index:
                    self.render_batch(selector,index)
        feedback,replies=self.batch_response[selector]
        failure=event["failure"]
        text=s.dump(dict(提示=event.get("notice"),失败原因=failure["reason"] if failure else None,线上响应=event.get("api_receipts",[]),
                         复用本地结果=event.get("local_cache",False),
                         自动回传核验=event.get("local_checks",[]),最终结果=event["rows"]))
        replies[index]=text
        if selector.currentIndex()==index or not entries:
            feedback.setPlainText(text)
        else:
            selector.setCurrentIndex(index)

    def show_decision_feedback(self,event):
        if event.get("phase") == "inspection_failure":
            self.archive_experiment(dict(mode="file_identification", stage=event["stage"]),
                                    event["model"], error=event["error"])
            return
        if event.get("phase") == 4:
            self.recommend_json.setPlainText(event.get("notice") or "正在后台准备算法方案。")
            return
        self.show_batch_reply(self.decision_batch_index,event)

    def decision_edited(self):
        self.batch_replies.clear()
        self.decision_batches=[]
        self.batch_error=""
        self.set_batch_view(self.decision_batch_index,[])
        self.gated={}
        self.reset_target()
        self.decision_send.setEnabled(False)
        if self.scan is not None:
            self.show_local_explanation()
            self.update_original_background()
        if self.decision_json.document().isEmpty():
            self.batch_timer.stop()
            self.refresh_decision_send()
        else:
            self.batch_timer.start(280)

    def prepare_edited_batches(self):
        if self.thread is not None:
            self.batch_timer.start(200)
            return
        text=self.decision_json.toPlainText()

        def finish(result):
            self.decision_batches,self.batch_error=result
            self.set_batch_view(self.decision_batch_index,self.decision_batches)
            self.refresh_decision_send()
            if self.auto_run and self.auto_phase=='prepare':
                if self.decision_send.isEnabled():
                    self.auto_phase='analyze'
                    self.record_step('数据核验','正在检查字段、单位和工程依赖')
                    self.report_milestone('正在核验数据并准备处理方案…')
                    self.send_decision()
                else:
                    self.auto_run=False
                    self.auto_phase=None
                    self.error(ValueError(self.batch_error or '数据请求、目标模型或 API 连接未就绪。'))

        def prepare(_):
            try:
                draft=json.loads(text)
                if isinstance(draft,dict) and draft.get("stage")=="decision" and draft.get("catalog_first") is True and isinstance(draft.get("sources"),list):
                    from .three_phase import classification_request
                    classified=classification_request(self.scan,draft)
                    first=request_batches.Batch(s.preview(classified),tuple(row["id"] for row in classified["files"]))
                    return [first],""
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                return [],str(error)
            return [],""

        self.work(prepare,finish)

    def refresh_decision_send(self):
        has_key=bool(self.effective_api_key())
        mock=self.mock.isChecked()
        try:
            draft=json.loads(self.decision_json.toPlainText())
            valid=isinstance(draft,dict) and draft.get("stage")=="decision" and draft.get("catalog_first") is True and isinstance(draft.get("sources"),list)
        except ValueError:
            draft={}
            valid=False
        self.decision_send.setEnabled(self.scan is not None and valid and any(not batch.blocked for batch in self.decision_batches)
                                      and self.decision_model is not None and (has_key or mock or self.scan.get('on_demand')))
        lines=["开始后自动完成目录检查、按需读取与方案核验；在第二步确认方案后执行处理。",
               "先发每个文件的结构与脱敏片段。DeepSeek 给出分类后，平台发送完整字段目录、变量引用和对应的脱敏工程说明。",
               "推荐优先使用扰动统计摘要。证据不足时，DeepSeek 可请求指定字段的元数据和有限保序扰动样本，零值保留。",
               "原始观测序列、精确时刻与位置留在本机。各阶段优先整包发送，官网明确拒绝容量时自动分批。"]
        if self.scan is not None and self.scan.get('on_demand'):
            lines=["开始后，DeepSeek在本次输入范围内按需列目录、读表头、查说明和工程依赖。",
                   "所请求的元数据、文本片段和少量表格样例将发送至DeepSeek；未请求文件不深读。",
                   "每次只读工具在独立子进程执行，临时文件随后清理；工具与依据保留在决策记录中。"]
            if not (has_key or mock):
                lines=["当前使用本地检查。平台将读取可用表头和工程控制，继续核验已有任务声明。"]
        if self.decision_model is None:
            lines.append("请在首页选择目标模型，然后开始自动处理。")
        else:
            lines.append(f"目标模型：{discovery.MODELS[self.decision_model]}。更换模型会重新生成待审核内容。")
        if valid:
            if self.decision_batches:
                lines.append("可在「融合判断 · 实际分批」查看各阶段的请求和反馈。")
                for batch in self.decision_batches:
                    if batch.blocked:
                        lines.append(f"待处理 · {'、'.join(batch.ids)} · {batch.blocked}")
            elif self.batch_error:
                lines.append(f"生成待发批次失败：{self.batch_error}")
            if self.scan is not None and self.scan.get("shallow"):
                lines.append("当前仅列出输入目录，待DeepSeek按需检查。" if self.scan.get('on_demand') else
                             f"已浅读 {len(self.scan['rows'])} 个文件，完整字段和工程说明在分类后读取。")
            documents=draft.get("engineering_documents",[])
            modes={"full":"脱敏全文","mixed":"保留说明，替换原始数据",
                   "data":"仅发数据结构","unknown":"用途待确认，仅发结构","unread":"未读取正文"}
            if isinstance(documents,list):
                readable=[doc for doc in documents if isinstance(doc,dict)]
                complete=sum(doc.get("sharing")=="full" for doc in readable)
                sources=draft.get("sources",[])
                count=sum(len(source.get("fields",[])) for source in sources)
                if sources or readable:
                    lines.append(f"当前草稿包含 {len(sources)} 个数据来源、{count} 个字段和 {complete} 份工程说明全文。")
                for doc in readable:
                    portions=[row.get("path","") for row in doc.get("replaced_sections",[]) if isinstance(row,dict)]
                    hint=(" · 替换位置 " + "、".join(portions[:12])) if portions else ""
                    if len(portions)>12:
                        hint+=f" 等 {len(portions)} 处，完整位置见 JSON"
                    lines.append(f"{doc.get('id','工程成员')} · {modes.get(doc.get('sharing'),'见 JSON')} · "
                                 f"{doc.get('classification_reason','')}{hint}")
            comparisons={"same":"相同","different":"不同","unknown":"待核验","not_comparable":"基准或单位不可直接比较",
                         "ranges_overlap":"范围重叠","ranges_disjoint":"范围不重叠","sampled_ranges_overlap":"抽样范围重叠"}
            for pair in draft.get("candidates",[])[:40]:
                if not isinstance(pair,dict) or not isinstance(pair.get("resolution_comparison"),dict):
                    continue
                facts=pair["resolution_comparison"]
                def word(key):
                    value=facts.get(key)
                    return comparisons.get(value,"待核验") if isinstance(value,str) else "待核验"
                lines.append(f"{pair.get('id','候选')} · 网格间距{word('grid_spacing')}，"
                             f"时间间隔{word('time_spacing')}，时间覆盖：{word('time_coverage')}。")
        elif self.decision_json.toPlainText().strip():
            lines.append("当前 JSON 格式有误，请修正后发送。")
        self.ui.plain(self.send_explanation, "\n\n".join(lines))

    def show_local_explanation(self, reply=None, checked=()):
        labels={"fusion":"融合","align_time":"统一时间分辨率","align_space":"统一空间分辨率",
                "compare_station_grid":"站点与网格配对","convert_units":"单位换算","convert_format":"格式转换",
                "preprocess":"统一统计窗口及换算","direct":"分别使用","insufficient":"依据不足","reject":"明确反对处理","pending_goal":"处理目标待确认"}
        self.operation_labels=labels
        count=sum(bool(row["fields"]) for row in self.scan["rows"])
        model_name=discovery.MODELS.get(self.decision_model,"尚未选择")
        lines=[f"目标模型：{model_name}。",(f"已浅读 {len(self.scan['rows'])} 个成员，由 DeepSeek 在自动流程中按需检查。"
                if self.scan.get("shallow") else f"已登记 {len(self.scan['rows'])} 个成员，读取到 {count} 份数据的字段信息。"),
               (f"DeepSeek 提出 {len(self.candidates)} 组候选。" if reply is not None
                else "DeepSeek 在自动流程中根据实际字段匹配处理候选。")]
        if self.scan.get('on_demand'):
            lines[1] = (f"已采集 {len(self.scan.get('file_cards', ()))} 个文件的结构信息，等待 DeepSeek 判断类型并定向检查。" if self.scan.get('shallow') else
                        f"已按需检查 {len(self.scan['rows'])} 份文件，其余文件尚未读取。")
            if reply is None:
                lines[2] = "DeepSeek 将根据工具实际读取的证据提出候选，未知信息保留待核验。"
            elif reply.get('mode')=='本地检查':
                if any(row.get("origin") == "verified_station_grid_fields" for row in reply.get("decisions", ())):
                    lines[2] = "已根据原始字段核对站点观测与网格的绑定，可查看本地配对和试跑检查。"
                else:
                    lines[2] = "已按本地文件核验工程及已声明任务，线上推荐未完成。"
        deferred=[row for row in self.scan["rows"] if not row["fields"] and
                  any("预算" in reason or "定向" in reason for reason in row["pending"])]
        if deferred:
            lines.append(f"{len(deferred)} 个成员的字段尚未核验。可在「原始 JSON」查看具体文件和原因。")
        if self.scan.get("candidate_scan_limit"):
            lines.append("本次已达到候选配对预算。已读字段仍列在本地字段清单。")
        research = self.scan.get("research_tasks",{}).get(self.decision_model,[])
        if research:
            lines.append("已识别科研任务："+"、".join(task["label"] for task in research)+"。")
        from .native_dispatch import explain as explain_native
        lines.extend(explain_native(self.scan.get("native_model_probes",{}).get(self.decision_model)))
        if self.original_background_ready():
            lines.append("已识别工程任务；通过契约检查后由自动流程继续处理。")
        if self.decision_model=="cmaq":
            from .cmaq_grid_audit import explain
            lines.extend(explain(self.scan.get("cmaq_grid_checks",[])))
        field_uses=reply.get("field_uses",{}) if reply is not None else {}
        for cid,(left,right,actions) in self.candidates.items():
            sources=[]
            for index,fid,field in (left,right):
                row=self.scan["rows"][index]
                roles="、".join(discovery.ROLE_LABELS[r] for r in row["roles"] if r in discovery.ROLE_LABELS)
                if not roles and fid in field_uses:
                    use=field_uses[fid]
                    roles=f"{use['use']}；依据：{use['evidence']}"
                if not roles:
                    if reply is None:
                        roles="待 DeepSeek 判断用途"
                    elif reply.get("failures"):
                        roles="用途判断未完成"
                    else:
                        roles="用途待核验"
                sources.append(f"{PurePosixPath(row['name']).name} · {field['name']}（{roles}）")
            lines.append(f"{cid}  {' 与 '.join(sources)}\n  可核验操作：{'、'.join(labels[a] for a in actions)}")
        if reply is None:
            lines.append("DeepSeek给出建议后，平台核对单位、语义、时空覆盖和算法输入条件；缺少依据会明确暂停。")
        else:
            decisions=reply.get("decisions",[])
            passed=sum(row["status"]=="通过" for row in checked)
            planned=sum(row["status"]!="通过" and row.get("next_step") in {"recommendation_only","alignment_then_fusion"} for row in checked)
            result=[f"{reply['mode']}：{len(decisions)} 条判断，{passed+planned} 项进入算法推荐。"]
            usage=request_batches.describe_usage(reply)
            if usage:
                result.append(usage)
            if reply.get("failures"):
                for failure in reply["failures"]:
                    if 'stage' in failure:
                        result.append(f"{failure['stage']} · {failure['reason']}")
                        continue
                    state="全文超限，未发送" if failure.get("blocked") else "待重试"
                    result.append(f"第 {failure['batch']} 批{state} · {'、'.join(failure['ids'])} · {failure['reason']}")
                if any(not failure.get("blocked") for failure in reply["failures"]):
                    result.append("本次有未完成检查；保留失败原因，不自动无限重试。")
            if not passed and any(row["status"]=="待确认用途" for row in checked):
                result.append("本次处理目标仍待确认。平台会另行核验可比较的分辨率差异。")
            elif not passed and not planned:
                result.append("当前没有可进入算法推荐的任务。")
            if passed or planned:
                result.append("判断与算法建议已生成，详见处理依据页。")
            from .decision_checks import CHECKS
            for record in reply.get("local_checks",[]):
                result.append(render_local_check(record,CHECKS))
            for decision in decisions:
                action=labels.get(decision["action"],decision["action"])
                goal=decision.get("goal")
                purpose=discovery.TASK_GOALS.get(goal,"待定")
                author="平台（对话状态）" if decision.get("origin")=="platform" else "DeepSeek"
                result.append(f"{decision['candidate']} · {author}：{action}。任务目标：{purpose}。{decision['reason'] or '未给出理由'}")
            for local in checked:
                action=labels.get(local["action"],local["action"])
                status="处理目标待确认" if local["status"]=="待确认用途" else local["status"]
                result.append(f"{local['candidate']} · 平台核验{action}：{status}。{local['reason']}")
                if review:=local.get("fusion_review"):
                    verdict={"uphold":"认可拦截","retain":"保留融合建议","uncertain":"证据仍不足",
                             "unavailable":"未取得有效复核"}[review["verdict"]]
                    result.append(f"{local['candidate']} · DeepSeek 复核：{verdict}。{review['reason']}")
            lines=result+lines
        self.ui.plain(self.local_explanation, "\n\n".join(lines))

    def choose_decision_model(self):
        menu=QMenu(self)
        for model_id,name in discovery.MODELS.items():
            if model_id not in self.profiles and model_id!='data_only':
                continue
            action=menu.addAction(self.ui.tr(name))
            action.setEnabled(not(self.conversion_only.isChecked() and model_id=='data_only'))
            action.setCheckable(True)
            action.setChecked(model_id==self.decision_model)
            action.triggered.connect(lambda checked=False,mid=model_id:self.safe(lambda:self.set_decision_model(mid)))
        menu.exec(self.model_button.mapToGlobal(self.model_button.rect().bottomLeft()))

    def set_decision_model(self, model_id):
        if model_id in ('data_only','modflow6'):self.conversion_only.setChecked(False)
        if model_id==self.decision_model:
            return
        if 'modflow6' in (model_id, self.decision_model):
            self.reset_path()
        for widget in (self.conversion_only, self.replay_button, self.regime_button):
            widget.setVisible(model_id != 'modflow6')
        self.reset_presentation()
        self.decision_model=model_id
        show_constraints = (not self.conversion_only.isChecked()) and model_id not in (None, 'modflow6')
        self.target_grid_row.setVisible(show_constraints)
        self.target_time_row.setVisible(show_constraints)
        self.target_fmt_row.setVisible(show_constraints)
        grid_hint = '可选，例如 0.1,0.1；填写后作为硬性输出要求' if model_id == 'data_only' else f'可选，留空按 {discovery.MODELS[model_id]} 默认剖面；填写可覆盖中间对齐网格（度）'
        self.ui.hint(self.target_grid_input, grid_hint)
        if self.target_time_input.lineEdit() is not None:
            time_hint = ('可选；留空按数据类型自动推荐，例如 1h、6h、1D、1ME' if model_id == 'data_only'
                         else f'可选，留空按 {discovery.MODELS[model_id]} 默认/数据推荐，例如 1h、6h、1D')
            self.ui.hint(self.target_time_input.lineEdit(), time_hint)
        self.ui.text(self.model_button, f"目标模型 · {discovery.MODELS[model_id]}")
        self.model.setCurrentIndex(self.model.findData(model_id))
        if self.scan is not None:
            scan=self.scan
            self.decision_json.clear()
            def finish(value):
                summary,self.candidates=value
                self.detail.setPlainText(s.dump(discovery.local_overview(scan,self.candidates)))
                self.decision_json.setPlainText(s.dump(summary))
                self.show_local_explanation()
                self.update_original_background()
            self.work(lambda log:discovery.discover(scan,model_id),finish)

    def change_conversion_mode(self,checked):
        self.reset_path()
        self.reset_presentation()
        if checked and self.decision_model=='data_only':
            self.decision_model=None
            self.ui.text(self.model_button, '选择转换目标模型')
        show_constraints = (not checked) and bool(self.decision_model)
        self.target_grid_row.setVisible(show_constraints)
        self.target_time_row.setVisible(show_constraints)
        self.target_fmt_row.setVisible(show_constraints)

    def show_modflow_scan(self, value):
        from .modflow6_solver import installed_solver
        self.scan, self.scan_metrics, self.modflow_prepared = value
        self.clear_recommendation_cards()
        for text in self.modflow_prepared[-1]:
            label = QLabel()
            self.ui.text(label, text)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            self.recommend_cards.addWidget(label)
        outputs = ["水头"]
        models = getattr(self.modflow_prepared[0], "models", ())
        if "gwt" in models:
            outputs.append("浓度")
        if "gwe" in models:
            outputs.append("温度")
        self.modflow_solve=QCheckBox("同时运行本机 MODFLOW 6，导出" + "、".join(outputs) + "和对应收支")
        if not installed_solver():
            self.modflow_solve.setEnabled(False)
            self.ui.text(self.modflow_solve, "仅导出输入。可设置 ECODATA_MF6_EXE 为本机求解器绝对路径后重启。")
        self.recommend_cards.addWidget(self.modflow_solve)
        self.ui.refresh(self.modflow_solve)
        self.ui.text(self.recommendation_status, "MODFLOW 6 · 请核对输入与边界，点击「继续处理」生成模型输入。")
        self.search_button.setEnabled(True)
        self.tabs.setCurrentIndex(1)

    def show_conversion_scan(self,value):
        self.scan,self.scan_metrics=value
        self.auto_run=False;self.auto_phase=None
        self.clear_recommendation_cards()
        card=QFrame();card.setObjectName('recommendationCard')
        layout=QVBoxLayout(card)
        for text in [f'仅转换 · {discovery.MODELS[self.decision_model]}',
                     f"已登记 {len(self.scan['rows'])} 个输入成员，尚未确认转换通过。",
                     '执行步骤：读取所需数据 → 核验最低必要条件 → 原生格式写出 → 回读检查。',
                     '不推荐融合算法、不运行变异搜索；缺少关键科学信息时列明原因，不补造完整工程。']:
            label=QLabel(text);label.setWordWrap(True);layout.addWidget(label)
        self.recommend_cards.addWidget(card)
        self.ui.refresh(card)
        self.ui.text(self.recommendation_status, '仅转换 · 点击继续后，由公共组件写出器检查最低必要数据并转换；不运行融合、评分或变异搜索。')
        self.ui.plain(self.local_explanation, '可由输入确认的名称、日期等沿用既有自动补齐机制。单位、时间基准、坐标及必要目标资源不足时，明确给出缺项。组件输出不代表完整工程已可运行。')
        self.search_button.setEnabled(True)
        self.tabs.setCurrentIndex(1)
        self.report_milestone('仅转换输入已登记，请确认后继续。')

    def execute_conversion_only(self):
        assert_current(self.scan)
        if self.decision_model not in self.profiles:raise ValueError('请选择转换目标模型')
        if self.run_temp is not None:self.run_temp.cleanup()
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix='conversion-only-')
        folder=Path(self.run_temp.name);scan=self.scan;model=self.decision_model
        self.result=self.review_reply=self.approved=None
        self.export_button.setEnabled(False);self.set_candidate_options(None)
        self.tabs.setCurrentIndex(2)
        self.result_cards.reset('正在转换并检查真实输出；未运行融合和搜索…',processing=True)
        key=self.effective_api_key()
        self.work(lambda log:s.run_original_workbench(scan,model,folder,log,declared_only=True,api_key=key),
                  lambda result:self.show_result(result,model))

    def scan_now(self):
        path=self.path.text().strip().strip('"')
        if not path:
            path=QFileDialog.getOpenFileName(self,self.ui.tr("选择数据文件或压缩包（文件夹可直接输入或拖入）"))[0]
            if not path:
                return
            self.path.setText(path)
        candidate=path.strip("'").strip()
        if re.fullmatch(r"(?:Bearer\s+)?sk-[A-Za-z0-9_-]{8,}",candidate,re.IGNORECASE):
            self.path.clear()
            self.tabs.setCurrentIndex(0)
            self.edit_api_key()
            raise ValueError('这里需要本地数据路径。请把密钥粘贴到顶部 DeepSeek API Key 输入框。')
        requirements=self.task_requirements()
        def scan_job(log):
            log("正在列出目录并采集文件结构信息…")
            from .file_agent import scan_index
            scanned,metrics=scan_index(path,progress=log,model=self.decision_model)
            log("本地结构采集完成，等待 DeepSeek 判断文件类型…")
            summary,candidates=discovery.discover(scanned,self.decision_model,task_goal='evaluate_gain')
            summary['task_requirements']=requirements
            return scanned,metrics,summary,candidates
        self.work(scan_job,self.show_scan)

    def task_requirements(self):
        if self.conversion_only.isChecked():
            return {}
        requirements={}
        if self.target_grid_input.text().strip():
            from ecodata.spatial.regridding import target_grid_spec
            parts=re.split(r'[,，×x\s]+',self.target_grid_input.text().strip())
            if len(parts)!=2:raise ValueError('目标网格请填写纬度和经度两个间距，例如0.1,0.1；单位为度')
            requirements['target_grid']=target_grid_spec(dict(crs='EPSG:4326',latitude_step=float(parts[0]),longitude_step=float(parts[1]),extent='intersection'))
        time_text=self.target_time_input.currentText().strip()
        if time_text:
            from ecodata.temporal.semantic import normalize_frequency
            try:
                requirements['target_frequency']=normalize_frequency(time_text)
            except Exception as exc:
                raise ValueError('目标时间分辨率请填写合法频率，例如 1h、6h、1D、1ME') from exc
        fmt_choice=self.target_fmt_input.currentData()
        if fmt_choice:
            requirements['target_format']=str(fmt_choice)
        return requirements

    def show_scan(self,value):
        scan,self.scan_metrics,summary,candidates=value
        automatic=self.auto_run
        self.reset_path()
        self.auto_run=automatic
        self.auto_phase='prepare' if automatic else None
        self.scan=scan
        self.record_step('读取输入',f"已采集 {len(scan.get('file_cards', ()))} 个文件的结构信息")
        if not self.wrf_gap_only():
            self.report_milestone('目录已准备，等待 DeepSeek 判断文件类型。')
        context=scan.get('saved_input_context')
        if context:
            self.log_event('历史上下文 · 原包SHA256匹配\n证据状态 · '+context['status']+'\n'+context.get('explanation',''))
        self.candidates=candidates
        self.fill_page()
        self.detail.setPlainText(s.dump(discovery.local_overview(scan,candidates)))
        self.decision_json.setPlainText(s.dump(summary))
        self.show_local_explanation()
        self.update_original_background()
        self.tabs.setCurrentIndex(0)
        if automatic and self.wrf_gap_only():
            self.auto_run=False
            self.auto_phase=None
            self.batch_timer.stop()
            self.execute_now()

    def wrf_gap_only(self):
        tasks = (self.scan or {}).get('research_tasks', {}).get(self.decision_model, [])
        return len(tasks) == 1 and tasks[0]['tool'] == 'wrf_station_gap'

    def original_background_ready(self):
        if self.scan is None:
            return False
        report = self.scan.get("native_model_probes",{}).get(self.decision_model,{})
        return (bool(self.scan.get("research_tasks",{}).get(self.decision_model))
                or report.get("status")=="declared"
                or report.get("status")=="project")

    def component_confirmation_ready(self):
        report=(self.scan or {}).get('native_model_probes',{}).get(self.decision_model,{})
        return bool(report.get('component_candidate') and not self.candidates and not discovery.blocking_checks(self.checked_decisions))

    def update_original_background(self):
        if self.wrf_gap_only():
            self.ui.text(self.recommendation_status, '已识别 WRF 站点补缺。将用训练小样本请 DeepSeek 提名，并在本地评分。')
            self.ui.text(self.search_button, '开始小样本推荐')
            self.search_button.setEnabled(True)
        elif self.original_background_ready():
            note = ('已识别组件转换候选；确认继续后核验最低必要数据。' if self.component_confirmation_ready()
                    else '已识别工程任务；查看方案与检查依据后确认继续。')
            if self.decision_model == 'wrf':
                note += ' 当前未匹配到本站点补缺入口所需的 WRF 同时段网格与站点表。'
            self.ui.text(self.recommendation_status, note)
            self.search_button.setEnabled(True)

    def send_decision(self):
        assert_current(self.scan)
        if self.decision_model is None:
            raise ValueError("请先选择目标模型")
        edited=self.decision_json.toPlainText()
        summary=json.loads(edited)
        if not isinstance(summary,dict) or summary.get("stage")!="decision" or summary.get("catalog_first") is not True or not isinstance(summary.get("sources"),list):
            raise ValueError("请保留 stage=decision、catalog_first 和 sources 字段目录")
        if summary.get("target_model")!=dict(id=self.decision_model,name=discovery.MODELS[self.decision_model]):
            raise ValueError("JSON 中的目标模型需与首页选择一致")
        batches=self.decision_batches
        if not any(not batch.blocked for batch in batches):
            raise ValueError(self.batch_error or "未生成待发批次")
        scan,mock=self.scan,self.mock.isChecked()
        self.gated={}
        key=self.effective_api_key()
        self.reset_target()
        self.recommendation_review_busy=True
        self.refresh_recommendation_action()
        def decide(log,feedback):
            from .three_phase import run
            def record_failure(stage, reason):
                if not mock and key:
                    feedback(dict(phase="inspection_failure", stage=stage, model=summary["target_model"]["id"],
                                  error=reason))
            try:
                reply,checked,gated,candidates,approved,full_scan=run(scan,summary,self.batch_replies,mock,key,log,feedback)
            except Exception as exc:
                record_failure("", exc)
                raise
            # Report only terminal failures. A recovered length limit is not
            # a failed experiment. Later engineering work has its own receipt.
            failure=next((row for row in reply.get("failures",[]) if isinstance(row,dict)
                          and row.get("stage")=="线上识别"),None)
            if failure:
                record_failure(failure.get("request_stage",""), failure["reason"])
            if full_scan.get('file_agent_audit'):
                (Path(self.task.name)/'file-inspection.json').write_text(s.dump(dict(
                    inspection=full_scan['file_agent_audit'], rows=full_scan['rows'])), encoding='utf8')
            eligible=any(row["status"]=="通过" or row.get("next_step") in {"original_workbench","recommendation_only","alignment_then_fusion"}
                         for row in checked)
            if reply.get('mode') != '本地检查':
                eligible = eligible or bool(discovery.engineering_fusion_targets(approved))
            rows=[]
            if eligible:
                plan=recommendations.make_request(full_scan,approved,checked,gated,
                                                  local_checks=reply.get("local_checks",[]),sampled_workflow=True)
                feedback(dict(phase=4, notice="正在后台请求 DeepSeek 推荐算法…"))
                rows,receipt=recommendations.recommend_plan(plan,reply['decisions'],mock=mock,api_key=key,
                                                             progress=log,scan=full_scan,gated=gated)
                notices={'SIMULATED':'模拟推荐，未联网。','COMPLETED':'已收到 DeepSeek 算法推荐。',
                         'STATION_PENDING':'站点融合暂待核验，请查看检查详情。',
                         'PLATFORM_FALLBACK':'线上推荐未完成，保留平台已有候选。'}
                feedback(dict(phase=4, notice=notices[receipt['status']]))
                log("正在本地复查留出的数据窗口…")
                recommendations.review_holdouts(full_scan,approved,plan,rows,gated)
                revisions = recommendations.retry_bayesian_reviews(full_scan, approved, plan, rows, gated,
                                                                  mock=mock, api_key=key, progress=log)
                receipt["api_receipts"].extend(revisions)
                reply['algorithm_recommendation']=receipt
                reply['api_receipts']=[*reply.get('api_receipts',[]),*receipt['api_receipts']]
                final_receipt = recommendations.finalize_recipes(plan, rows, mock=mock, api_key=key, progress=log)
                if final_receipt:
                    reply["final_algorithm_recommendation"] = final_receipt
                    reply["api_receipts"].extend(final_receipt["api_receipts"])
                rows.extend(recommendations.reviewed_standalone_alignment(full_scan, approved, checked, gated, rows))
                reply['batch_count']=len(reply['api_receipts'])
                from .holdout_plan import snapshot
                (Path(self.task.name)/'algorithm-recommendation.json').write_text(s.dump(dict(
                    plan=plan, receipt=receipt, final_receipt=final_receipt, rows=rows,
                    numeric_exposure=snapshot(full_scan),
                    shared_samples={fid:{k:v for k,v in entry.items() if k != 'samples' and not k.startswith('_')}
                                    for fid,entry in full_scan.get('shared_sample_registry',{}).items()},
                    station_acceptance_plans={f"{cid}:{action}": task["station_acceptance_plans"]
                                              for (cid, action), task in gated.items()
                                              if "station_acceptance_plans" in task},
                    holdout_plans={f"{cid}:{action}": task["locked_holdout"] for (cid, action), task in gated.items()
                                   if "locked_holdout" in task})),encoding='utf8')
            return reply,checked,gated,candidates,rows,full_scan

        def finish(value):
            reply,checked,gated,candidates,rows,full_scan=value
            if 'algorithm_recommendation' not in reply:
                self.ui.hint(self.recommend_json, '本轮没有通过本地核验、可进入算法推荐的任务。可到第二步查看待核实事项。')
            self.scan=full_scan
            self.fill_page()
            self.candidates=candidates
            self.gated=gated
            self.update_task_checks(checked)
            self.show_local_explanation(reply,checked)
            self.detail.setPlainText(s.dump(dict(
                DeepSeek=reply, 本地核验=checked, 文档核对=full_scan.get('document_evidence_checks',[]),
                方案状态=[recommendations.display_record(row) for row in rows],
                扫描依据=discovery.local_overview(full_scan,candidates))))
            self.render_recommendations(dict(reply,recommendations=rows))
            facts=[f"已按需读取 {len(full_scan['rows'])} 份资料；形成 {len(candidates)} 组候选，{len(rows)} 项建议。"]
            for source in [v for v in full_scan['rows'] if any(not f.get('axis') for f in v['fields'])][:3]:
                fields=[f"{f['name']}（{f.get('unit') or '单位未确认'}）" for f in source['fields'] if not f.get('axis')][:2]
                facts.append('数据事实 · '+PurePosixPath(source['name']).name+' · '+'、'.join(fields))
            for item in checked[:3]:facts.append(f"{item['candidate']} · {self.operation_labels.get(item['action'],item['action'])} · {item['status']}：{item['reason'][:160]}")
            heldout=[result for row in rows for result in row.get('local_holdout_review',[])]
            if heldout:
                counts={status:sum(item['status']==status for item in heldout) for status in ('checked','pending','failed')}
                facts.append(f"本地留出回检 · 已核验 {counts['checked']} · 待核实 {counts['pending']} · 失败 {counts['failed']}")
            if full_scan.get('saved_input_context'):facts.append('历史约定 · '+full_scan['saved_input_context'].get('explanation',''))
            self.log_event('\n'.join(facts),algorithm=True)
            self.record_step('数据核验',('部分检查未完成' if reply['failures'] else '本轮检查已结束')+
                f"，已检查 {len(full_scan['rows'])} 份资料")
            if rows:
                self.record_step('处理方案',f'已生成 {len(rows)} 项建议，等待确认')
            self.ai_advice_button.setEnabled(bool(rows))
            self.update_original_background()
            self.tabs.setCurrentIndex(1 if rows or self.original_background_ready() or reply.get('failures') else 0)
            self.log_event(self.ui.source(self.local_explanation, "plain", self.local_explanation.toPlainText()))
            if self.auto_run:
                self.continue_automatically(reply,checked)
            else:
                from .issues import checks, inspection_checks, recommendation_checks
                from .release_gate import selectable
                problems = [*checks(checked, reply['failures']), *recommendation_checks(rows)]
                if not (any(selectable(row) and not row.get('advisory_only') for row in rows)
                        or self.component_confirmation_ready() or self.original_background_ready()):
                    problems.extend(inspection_checks(full_scan, self.decision_model, reply))
                self.present_issues(problems)
                self.report_milestone('本轮检查已结束，请查看核验结果。')
            self.recommendation_review_busy=False
            self.send_next_automatic_fallback()
        self.work(decide,finish,feedback=self.show_decision_feedback)

    def clear_recommendation_cards(self):
        self.recommendation_checks.clear()
        self.recommendation_cards_view.show()
        self.recommendation_details_button.hide()
        for layout in (self.recommend_cards,self.recommendation_detail_cards):
            while layout.count():
                item=layout.takeAt(0)
                widget=item.widget()
                widget.hide()
                widget.deleteLater()

    def open_recommendation_details(self):
        if self.recommendation_detail_cards.count():
            self.drawer.open_page('检查详情与未采用方案',self.recommendation_details_view,self.recommendation_details_button)
        else:
            self.open_issues()

    def graph_selection_hint(self):
        alignments={}
        for row,check in zip(self.recommendation_rows,self.recommendation_checks):
            if row.get('graph') is not None and isinstance(row.get('alignment'),str) and check is not None and check.isChecked():
                alignments.setdefault(row['task'],set()).add(row['alignment'])
        return next((f'{task} 勾选了不同的网格对齐方法。一次搜索共用同一份对齐输入，请保留同一对齐方法下的起点。'
                     for task,values in alignments.items() if len(values)>1),'')

    def refresh_recommendation_action(self):
        from .release_gate import selectable
        if self.decision_model == "modflow6":
            self.search_button.setEnabled(self.modflow_prepared is not None and self.thread is None)
            return
        if self.conversion_only.isChecked():
            return
        busy=self.recommendation_review_busy
        available=[row for row in self.recommendation_rows if selectable(row) and not row.get('advisory_only')]
        hidden=len(self.recommendation_rows)-len(available)
        online_issue=next((row['problem'] for row in self.current_issues if row.get('stage')=='线上识别'), '')
        note=f'线上识别未完成。{online_issue.rstrip("。")}。\n' if online_issue else ''
        self.recommendation_cards_view.setVisible(not busy and bool(available))
        self.recommendation_details_button.setVisible(bool(hidden or self.current_issues))
        self.ui.text(self.recommendation_details_button, f'查看检查详情（{hidden}项未采用或待核验）' if hidden else '查看具体检查问题')
        self.recommendation_details_button.setEnabled(not busy)
        for row,check in zip(self.recommendation_rows,self.recommendation_checks):
            if check is not None:
                check.setEnabled(not busy and selectable(row) and not row.get('advisory_only'))
        if busy:
            self.ui.text(self.recommendation_status, '正在自动完成方案检查和必要的补充推荐，请稍候。完成后会显示可以继续的方案。')
            self.ui.text(self.search_button, '正在检查，请稍候…')
            self.search_button.setEnabled(False)
        elif (hint:=self.graph_selection_hint()):
            self.ui.text(self.recommendation_status, hint)
            self.ui.text(self.search_button, '请选择相同对齐方法的起点')
            self.search_button.setEnabled(False)
        elif available:
            self.ui.text(self.recommendation_status, note+f'自动检查已结束，{len(available)}个方案可以继续。请核对处理依据后继续，实际效果仍由本地执行和复核决定。')
            self.ui.text(self.search_button, '继续处理')
            self.search_button.setEnabled(True)
        elif self.original_background_ready():
            self.ui.text(self.recommendation_status, note+'数据方案暂未通过检查，但已识别独立工程或组件入口，可以继续核验工程；不代表融合已通过。')
            self.ui.text(self.search_button, '继续工程核验')
            self.search_button.setEnabled(True)
        else:
            from .release_gate import explanation
            reasons=list(dict.fromkeys(explanation(row['execution_release']).removeprefix('待放行 · ')
                for row in self.recommendation_rows if row.get('execution_release',{}).get('blockers')))
            reasons=list(dict.fromkeys(([online_issue] if online_issue else [])+
                [row['problem'].removeprefix('待放行 · ') for row in self.current_issues]+reasons))
            self.ui.text(self.recommendation_status, '暂不能继续：'+('；'.join(reasons[:3]) or '没有通过契约与评价条件检查的处理方案。请查看检查详情。'))
            self.ui.text(self.search_button, '暂不能继续')
            self.search_button.setEnabled(False)
        if self.tabs.currentIndex()==1:
            self.problem_panel.hide()

    def add_recommendation_card(self,rows,*,details=False):
        from .release_gate import selectable as allowed
        card=QFrame()
        card.setObjectName("recommendationCard")
        layout=QVBoxLayout(card)
        layout.setContentsMargins(14,10,14,11)
        layout.setSpacing(7)
        recipe=rows[0]
        private = recommendations.is_private_fusion_candidate(recipe)
        steps=recipe["steps"]
        kind="算法组合" if len(steps)>1 else "算法"
        title=QLabel('自动比较合法处理方案' if recipe.get('search_admission') else "融合方案待核验" if private else
                     recipe["name"] if recipe.get("station_baseline") or recipe.get("allow_grouped_regime_mutation") or recipe.get("advisory_only") or not steps
                     else f"{kind} · {recommendations.recipe_name(steps)}")
        title.setObjectName("recommendationTitle")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        layout.addWidget(title)
        if not private:
            description=QLabel(recipe.get("description") or recipe.get("reason") or "方案说明待补充")
            description.setTextFormat(Qt.TextFormat.PlainText)
            description.setWordWrap(True)
            description.setToolTip("算法编号："+ " → ".join(steps))
            layout.addWidget(description)
            graph=recipe.get("graph")
            if graph is not None:
                refs=[graph["output"],*(parent for node in graph["nodes"] for parent in node["parents"])]
                labels={ref:f"输入 {int(ref[7:])+1}" for ref in refs if ref.startswith("source:") and ref[7:].isdigit()}
                edges=[]
                for i,node in enumerate(graph["nodes"],1):
                    label=f"{i}. {recommendations.recipe_name([node['algorithm']])}"
                    edges.append(" + ".join(labels.get(p,p) for p in node["parents"])+" → "+label)
                    labels[node["id"]]=label
                edges.append("输出取自 "+labels.get(graph["output"],graph["output"]))
                connections=QLabel("\n".join(edges))
                connections.setTextFormat(Qt.TextFormat.PlainText)
                connections.setWordWrap(True)
                layout.addWidget(connections)
                if isinstance(recipe.get('alignment'),str):
                    layout.addWidget(QLabel('输入网格对齐方法 · '+recommendations.recipe_name([recipe['alignment']])))
        layout.addWidget(QLabel(f"适用任务 · {len(rows)} 项"))
        for row in rows:
            advisory=row.get("advisory_only")
            if row.get("alignment_plan"):
                layout.addWidget(QLabel(f"{row['task']} · 对齐与融合评估方案"))
                check=None
            else:
                label = ("以此方案为搜索起点" if row.get('starting_proposal') else
                         "使用此方案：比较合法候选，结果仍需复核" if row.get("search_admission") else
                         "使用此方案" if allowed(row) else "未采用，具体检查结果如下")
                check=QCheckBox(f"{row['task']} · {label}")
                check.setEnabled(allowed(row))
                check.setChecked(bool(allowed(row) and (row.get("final_verified_recommendation") or self.single_continue_option)))
                if not details:
                    layout.addWidget(check)
                else:
                    check.hide()
            audit = next((item["acceptance_sampling"] for item in row.get("local_holdout_review", ())
                          if "allowed_failures" in item.get("acceptance_sampling", {})), None)
            if audit and (details or row.get("station_baseline")):
                from .sampling_risk import recipe_summary
                sampling_label = QLabel(recipe_summary(audit))
                sampling_label.setWordWrap(True)
                layout.addWidget(sampling_label)
            coverage = next((item["date_coverage"] for item in row.get("local_holdout_review", ())
                             if item.get("date_coverage")), None)
            if coverage and details:
                source_days = " / ".join(str(number) for number in coverage["source_day_counts"])
                detail = QLabel(f"两源各含 {source_days} 个 UTC 日。共同日期跨度 {coverage['common_range_days']} 天，可独立回检 0 天。")
                detail.setWordWrap(True)
                layout.addWidget(detail)
            if allowed(row) and any(item.get("precipitation_trial") for item in row.get("local_holdout_review", ())):
                delivery = QPushButton("导出降水累计 NetCDF")
                delivery.clicked.connect(lambda checked=False, item=row: self.safe(lambda: self.deliver_netcdf_precipitation(item)))
                layout.addWidget(delivery)
            if row.get("execution_release") and not allowed(row):
                from .release_gate import explanation
                from .fallback_evidence import approved_fields, eligible
                pending_final = row.get("requires_final_confirmation") and row["execution_release"]["status"] == "released"
                gate = QLabel(row.get("baseline_block_reason") or (
                    "留出评分已通过，等待 DeepSeek 最终确认。" if pending_final else explanation(row["execution_release"])))
                gate.setWordWrap(True)
                gate.setTextFormat(Qt.TextFormat.PlainText)
                layout.addWidget(gate)
                if pending_final:
                    retry = QPushButton("重新请求最终推荐")
                    retry.clicked.connect(lambda checked=False, item=row: self.safe(lambda: self.retry_final_recipe(item)))
                    layout.addWidget(retry)
                if eligible(row) and self.scan and approved_fields(self.scan, row):
                    button = QPushButton(self.ui.tr("补充样本或审核全量副本"))
                    button.clicked.connect(lambda checked=False, item=row: self.safe(lambda: self.review_full_fallback(item)))
                    layout.addWidget(button)
                if not row.get("station_two_stage") and (row.get("independent_required") or (row.get("requires_final_confirmation") and any(
                        item.get("basis") in {"no_shared_holdout_days", "no_disjoint_partition"}
                        for item in row.get("local_holdout_review", ())))):
                    validation_button = QPushButton("选择新的独立数据复验")
                    validation_button.clicked.connect(lambda checked=False, item=row: self.safe(lambda: self.review_new_independent_data(item)))
                    layout.addWidget(validation_button)
                if not private and row["execution_release"]["status"] == "failed" and row.get("local_recipe_options"):
                    adjustment = QPushButton("调整候选并重新复验")
                    adjustment.clicked.connect(lambda checked=False, item=row: self.safe(lambda: self.adjust_review_candidate(item)))
                    layout.addWidget(adjustment)
                if self.scan and self.scan.get("engineering_docs"):
                    document_button = QPushButton("复查说明章节或观测表")
                    document_button.clicked.connect(lambda: self.safe(self.review_source_document))
                    layout.addWidget(document_button)
                if self.scan and any(item.get("runtime_manifest_eligible") and item["status"] == "pending"
                                     for item in self.scan.get("document_evidence_checks", ())):
                    runtime_button = QPushButton("核对运行时依赖清单")
                    runtime_button.clicked.connect(lambda: self.safe(self.review_runtime_dependencies))
                    layout.addWidget(runtime_button)
            self.recommendation_checks.append(check)
            if check is not None and recipe.get('graph') is not None and isinstance(recipe.get('alignment'),str):
                check.toggled.connect(self.refresh_recommendation_action)
            if private and not details:
                continue
            prefix = ("DeepSeek 全量回退推荐（待复验）：" if row.get("recommendation_origin") == "deepseek_fallback" and not allowed(row)
                      else "候选说明：" if row.get("execution_release") and not allowed(row) else "推荐理由：")
            reason_text=row["reason"].strip() or "DeepSeek 未提供理由。"
            if not details:
                if row.get("allow_grouped_regime_mutation"):
                    reason_text = "初步统一参数试跑未直接胜出，已自动转入分组与图变异搜索（paired_regimes/mutation），按各分组遮点恢复误差择优。完整证据可展开查看。"
                else:
                    reason_text=reason_text.split('。',1)[0][:200]+'。完整证据可展开查看。'
            reason=QLabel(('处理依据：' if not details else prefix) + reason_text)
            reason.setTextFormat(Qt.TextFormat.PlainText)
            reason.setWordWrap(True)
            layout.addWidget(reason)
            explanation=QPlainTextEdit()
            explanation.setReadOnly(True)
            members = row.get("execution_release", {}).get("members", ())
            self.ui.plain(explanation, recommendations.explanation_text(row)
                + ("\n\n此前方案检查（保留记录，不代表当前已通过）\n"
                   + recommendations.explanation_text(row["previous_recommendation_review"])
                   if row.get("previous_recommendation_review") else "")
                + ("\n工程成员放行与外发状态\n" + s.dump(members) if members else ""))
            explanation.setMaximumHeight(230)
            explanation.setAccessibleName('数据依据与推荐边界')
            explanation.hide()
            toggle=QPushButton('展开数据依据与检查前提')
            toggle.setCheckable(True)
            toggle.toggled.connect(explanation.setVisible)
            layout.addWidget(toggle)
            layout.addWidget(explanation)
        (self.recommendation_detail_cards if details else self.recommend_cards).addWidget(card)
        self.ui.refresh(card)

    def render_recommendations(self, reply):
        from .release_gate import selectable as allowed
        self.clear_recommendation_cards()
        rows=reply["recommendations"]
        final_rows = [recommendations.display_record(row) for row in rows if row.get("final_verified_recommendation")]
        self.recommend_json.setPlainText(s.dump(final_rows) if final_rows else "")
        groups={};hidden={}
        available=[row for row in rows if allowed(row) and not row.get('advisory_only')]
        self.single_continue_option=len(available)==1
        for row in rows:
            group=(row["task"],row["id"]) if row.get("advisory_only") or recommendations.is_private_fusion_candidate(row) else tuple(row["steps"])
            if row.get("graph") is not None:
                group=(row["task"], json.dumps([row["graph"], row.get("alignment"), row.get("scope"),
                                                row.get("resource_bindings")], sort_keys=True))
            target=groups if allowed(row) and not row.get('advisory_only') else hidden
            target.setdefault(group,[]).append(row)
        self.recommendation_rows=[row for group in [*groups.values(),*hidden.values()] for row in group]
        for group in groups.values():
            self.add_recommendation_card(group)
        for group in hidden.values():
            self.add_recommendation_card(group,details=True)
        self.refresh_recommendation_action()

    def retry_final_recipe(self, candidate):
        scan = self.scan
        assert_current(scan)
        plan = dict(target_model=dict(id=self.decision_model, name=discovery.MODELS[self.decision_model]),
                    tasks=[dict(id=candidate["task"], operation="fusion", allowed_recipes=candidate["local_recipe_options"])])
        mock = candidate.get("recommendation_origin") == "simulated"
        key = self.effective_api_key()

        def request(log):
            trial = dict(candidate)
            receipt = recommendations.finalize_recipes(plan, [trial], mock=mock, api_key=key, progress=log)
            assert_current(scan)
            return trial, receipt

        def finish(result):
            if self.scan is not scan:
                return
            trial, receipt = result
            candidate.update(trial)
            self.render_recommendations(dict(recommendations=list(self.recommendation_rows), mode="最终推荐复核"))
            self.detail.appendPlainText(s.dump(dict(最终推荐回执=receipt)))

        self.work(request, finish)

    def send_next_automatic_fallback(self):
        """Resume local exploration and flag unused development support, without uploading holdouts."""
        from .fallback_evidence import approved_fields, available_supplement, eligible
        if self.thread is not None:
            return False
        rows = list(self.recommendation_rows)
        if self.scan:
            # Numerical revisions already ran via retry_bayesian_reviews. Keep a
            # rejected graph rejected; an eligible alternative is search-only.
            recommendations.continue_rejected_search(rows, self.gated)
            if len(rows) != len(self.recommendation_rows):
                self.render_recommendations(dict(recommendations=rows))
            for row in rows:
                if not eligible(row) or "available_development_samples" in row:
                    continue
                fields = approved_fields(self.scan, row)
                count = available_supplement(self.scan, fields)
                if count:
                    row["available_development_samples"] = count
                    self.show_progress(self.ui.tr("已找到未使用的开发样本，可在检查详情中确认补样。")
                                       + f" {row['task']} · {count}")
        self.recommendation_review_busy=False
        self.refresh_recommendation_action()
        return False

    def review_full_fallback(self, recommendation, *, automatic=False):
        from copy import deepcopy
        from uuid import uuid4
        from . import fallback_evidence as fallback

        scan = self.scan
        fields = fallback.approved_fields(scan, recommendation)
        if not fallback.eligible(recommendation) or not fields:
            raise ValueError("目前缺少科学依据或独立参考，请先补齐原始资料")
        previous_recommendation = deepcopy(recommendation)
        task = self.gated.get(tuple(recommendation["task"].split(":", 1)))
        fields = fallback.task_scoped_fields(scan, task, fields)
        key = self.effective_api_key()
        if not key or self.mock.isChecked():
            raise ValueError("发送补充证据需要已连接的 DeepSeek API")
        members = {scan["rows"][index]["name"]: index for index, _ in fields}
        if not automatic and len(members) > 1 and any("!/" in name for name in members):
            name, ok = QInputDialog.getItem(self, self.ui.tr("选择需要补样的 ZIP 成员"), self.ui.tr("授权范围"),
                                          ["全部获准成员", *members], 0, False)
            if not ok:
                return
            if name in members:
                fields = [item for item in fields if item[0] == members[name]]
        targets = {}
        tables = {scan["rows"][index]["name"]: index for index, _ in fields
                  if scan["rows"][index]["format"] in {"CSV", "TSV", "Excel"}}
        if automatic or scan.get("source_sampling_records"):
            tables = {}
        if tables:
            name, ok = QInputDialog.getItem(self, self.ui.tr("定向补样"), self.ui.tr("选择站点或工作表所在文件"),
                                          ["按当前覆盖范围补样", *tables], 0, False)
            if not ok:
                return
            if name in tables:
                index = tables[name]
                choices = ["站点", "工作表"] if scan["rows"][index]["format"] == "Excel" else ["站点"]
                mode, ok = self.ui.choice(self, "定向补样", "分组方式", choices, 0, False)
                if not ok:
                    return
                group, ok = QInputDialog.getText(self, self.ui.tr("定向补样"), self.ui.tr(f"输入{mode}名称，只用来在本地定位"))
                if not ok or not group.strip():
                    return
                targets[index] = ("station" if mode == "站点" else "sheet", group.strip())
        archive = Path(self.task.name) / f"outbound-evidence-{uuid4().hex}.zip"
        selected_classification = []

        def build_copy():
            classifications = [] if automatic else fallback.classification_fields(scan, fields)
            if classifications:
                options = {f"{scan['rows'][index]['name']} · {field['name']}": (index, field)
                           for index, field in classifications}
                selected, ok = QInputDialog.getItem(self, self.ui.tr("分类波段授权"), self.ui.tr("原样保留的分类波段"),
                    ["仅连续数值", *options], 0, False)
                if not ok:
                    return
                if selected in options:
                    selected_classification.append(options[selected])
            self.work(prepare, confirm)

        def prepare(log):
            if self.scan is not scan:
                raise ValueError("当前任务已变化")
            entries = fallback.build(scan, [*fields, *selected_classification], archive, log,
                                     include_native=not automatic and any(
                                         scan["rows"][index]["format"] == "GeoTIFF" for index, _ in fields))
            return entries, fallback.digest_file(archive)

        def confirm(value):
            entries, digest = value
            if self.scan is not scan:
                archive.unlink(missing_ok=True)
                raise ValueError("当前任务已变化")
            count = sum(item["records"] for item in entries)
            size = sum(item["bytes"] for item in entries)
            batches = sum(len(item["parts"]) for item in entries)
            native_parts = [part for item in entries for part in item.get("native_upload", ())]
            scope = "\n".join(f"{scan['rows'][index]['name']} · {field['name']}（"
                              + ("分类编码原样" if field.get("approved_classification") else str(field.get("unit"))) + "）"
                              + ("\n  合并的日分片：" + "、".join(
                                  PurePosixPath(name).name for name in scan["rows"][index]["precipitation_members"])
                                 if scan["rows"][index].get("precipitation_members") else "")
                              for index, field in [*fields, *selected_classification])
            if automatic:
                usage=scan.setdefault('automatic_supplement_budget',dict(used_requests=0))
                budget=fallback.automatic_budget(entries,usage['used_requests'])
                recommendation['supplementary_budget']=budget
                if not budget['allowed']:
                    archive.with_suffix('.budget.json').write_text(s.dump(budget),encoding='utf8')
                    archive.unlink(missing_ok=True)
                    self.show_progress(f"可选补充推荐预计 {batches} 个分片，超过自动联网预算 {budget['max_parts']}；已跳过此项外发，继续已验收方案和合法候选搜索。原失败结论保留。")
                    self.send_next_automatic_fallback()
                    return
                usage['used_requests']+=budget['reserved_requests']
                self.show_progress(f"正在向 DeepSeek 自动发送 {count:,} 条扰动记录，共 {batches:,} 个分片。")
            else:
                answer = QMessageBox.question(self, self.ui.tr("审核全量扰动证据"),
                    self.ui.tr(f"准备向 api.deepseek.com 分批发送 {count:,} 条获准数值记录，约 {size:,} 字节，{batches:,} 个数据分片。"
                    "若分片意见分散，将追加一次候选汇总请求。\n\n"
                    f"{scope}\n\n副本保留必要的网格或时间区间信息，省略站点编号和非选定字段。"
                    "随机扰动不提供正式的隐私保证。全量范围需重新取得独立回检证据。\n\n是否批准发送这个副本？"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    archive.unlink(missing_ok=True)
                    self.show_progress("全量扰动证据未发送")
                    return
            native_approved = False
            if native_parts and not automatic:
                native_bytes = sum(part["bytes"] for part in native_parts)
                native_answer = QMessageBox.question(self, self.ui.tr("附加原生 GeoTIFF 审核"),
                    self.ui.tr(f"是否另外上传 {len(native_parts)} 个原生 GeoTIFF 文件或图块，共 {native_bytes:,} 字节？\n"
                    "文件保留坐标系、位置、掩码及已获准的分类值。DeepSeek 将它们作为视觉资料解析，"
                    "可能按页计费。数值判断仍用前面已审核的 CSV。选择否将只发送 CSV。"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                native_approved = native_answer == QMessageBox.StandardButton.Yes

            from .independent_review import fields as bound_fields, invalidate

            def identity(index, field):
                return index, field["name"], field.get("sheet"), field.get("band")

            approved_sources = {identity(index, field) for index, field in [*fields, *selected_classification]}
            outbound = scan.setdefault("member_outbound", {})
            for item in entries:
                outbound[item["source_member"]] = "approved_pending_transmission"
            def overlaps(item):
                return not item.get("standalone_alignment") and any(
                    identity(index, field) in approved_sources for index, _, field in bound_fields(scan, item))

            def existing_task(item):
                return self.gated.get(tuple(item["task"].split(":", 1)))

            trigger_reason = fallback.trigger(recommendation)
            for item in self.recommendation_rows:
                if overlaps(item):
                    invalidate(scan, item, existing_task(item))
            self.render_recommendations(dict(recommendations=list(self.recommendation_rows), mode="已批准外发范围"))
            archive.with_suffix(".approval.json").write_text(s.dump(dict(
                digest=digest, fields=entries, trigger=trigger_reason, records=count,
                bytes=size, requests=batches, approved=True, native_geotiff=native_approved,
                authorization="automatic_numeric_rejection" if automatic else "manual_confirmation")), encoding="utf8")

            def transmit(log):
                assert_current(scan)
                return fallback.transmit(archive, entries, digest, api_key=key, progress=log,
                                         recipes=recommendation.get("local_recipe_options", ()),
                                         native_approved=native_approved,automatic=automatic)

            def sent(result):
                from .independent_review import start
                from .issues import checks, recommendation_checks
                for item in entries:
                    outbound[item["source_member"]] = "transmitted"
                candidate = start(previous_recommendation, result)
                rows = []
                for item in self.recommendation_rows:
                    if candidate is not None and item["task"] == recommendation["task"]:
                        continue
                    if overlaps(item):
                        invalidate(scan, item, existing_task(item))
                    rows.append(item)
                if candidate is not None:
                    invalidate(scan, candidate, existing_task(candidate))
                    rows.append(candidate)
                continuation = recommendations.supplementary_search_continuation(previous_recommendation, self.gated)
                if continuation is not None:
                    rows = [item for item in rows if not (
                        item["task"] == recommendation["task"] and item.get("search_admission"))]
                    rows.append(continuation)
                self.render_recommendations(dict(recommendations=rows, mode="全量分片复核"))
                self.present_issues([*checks(self.checked_decisions), *recommendation_checks(rows)])
                self.show_progress("补充推荐已结束；可继续合法候选变异，独立证据不足时保留基线，不确认精度提升。" if continuation else
                    "已形成新候选，等待独立数据复验" if candidate else
                    "已收齐分片回复，各分片依据尚不足以形成一致候选")
                self.detail.appendPlainText(s.dump(dict(分片回执=str(result["receipts"]), 已响应分片=result["received"],
                                                        形成待复验候选=candidate is not None, TIFF回执=result["native_receipts"])))
                if automatic:
                    self.send_next_automatic_fallback()

            self.work(transmit, sent)

        def consider(samples):
            supplemental = [item for item in samples if item["perturbed_samples"]]
            if not supplemental:
                build_copy()
                return
            answer = QMessageBox.question(self, self.ui.tr("先补充小样本"),
                self.ui.tr("已找到仍在推荐范围内、未发送的少量记录。先向 DeepSeek 发送这些扰动样本再判断？"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return

            def send_supplement(log):
                messages = [
                    dict(role="system", content='仅判断额外小样本是否解决覆盖问题，返回 JSON 键 needs_more（布尔值）和 reason。'),
                    dict(role="user", content=s.dump(dict(samples=supplemental,
                        blockers=[dict(reason=item["reason"], format=item.get("format"))
                                  for item in recommendation["execution_release"]["blockers"]]))),
                ]
                message, receipt = s.tool_turn(messages, [], key, log)
                answer = json.loads(message.get("content") or "{}")
                if type(answer.get("needs_more")) is not bool:
                    raise ValueError("DeepSeek 未明确说明补样是否充足")
                return answer, receipt

            def reviewed(value):
                answer, receipt = value
                from .holdout_plan import snapshot
                (Path(self.task.name)/"supplement-exposure.json").write_text(s.dump(snapshot(scan)), encoding="utf8")
                for index, _ in fields:
                    scan.setdefault("member_outbound", {})[scan["rows"][index]["name"]] = "supplement_reviewed"
                self.detail.appendPlainText(s.dump(dict(补样结论=answer, 回执=receipt)))
                if answer["needs_more"]:
                    build_copy()
                else:
                    self.show_progress("补样已完成 · 请核对回复并用独立数据复验")

            self.work(send_supplement, reviewed)

        if recommendation["execution_release"]["status"] == "failed":
            build_copy()
        else:
            self.work(lambda _: fallback.supplement(scan, fields, targets), consider)

    def check_deepseek_connection(self):
        from .deepseek_self_check import check

        key = self.effective_api_key()
        if not key:
            raise ValueError("请先在连接设置配置密钥，再运行合成数据自检")
        if QMessageBox.question(self, self.ui.tr("DeepSeek 联机自检"),
                self.ui.tr("是否向 DeepSeek 上传一张程序生成的 GeoTIFF，并发送两行合成 CSV 进行自检？"
                "不会读取当前项目文件。该调用可能产生少量 API 费用。"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return

        def complete(result):
            self.show_progress("DeepSeek 联机自检通过 · 原生 TIFF 上传及 CSV 计算响应已核验")
            self.detail.appendPlainText(s.dump(dict(合成数据联机自检=result)))
        self.work(lambda log: check(key, log), complete)

    def deliver_netcdf_precipitation(self, recommendation):
        from .independent_review import fields
        from .release_gate import require
        from .precipitation_delivery import export

        scan = self.scan
        require([recommendation])
        covered = {item["field"] for item in recommendation["local_holdout_review"] if item.get("precipitation_trial")}
        entries = {f"{scan['rows'][index]['name']} · {field['name']}": (index, field)
                   for index, fid, field in fields(scan, recommendation) if fid in covered}
        if not entries:
            raise ValueError("没有已核验的降水率字段")
        entry, ok = QInputDialog.getItem(self, self.ui.tr("导出降水累计"), self.ui.tr("字段"), list(entries), 0, False)
        if not ok:
            return
        periods = ["保留原始时间区间", "仅导出证据完整的 UTC 日累计"]
        period, ok = self.ui.choice(self, "导出时间口径", "目标", periods, 0, False)
        if not ok:
            return
        name, _ = QFileDialog.getSaveFileName(self, self.ui.tr("保存降水产品"), "precipitation-amount.nc", "NetCDF (*.nc)")
        if not name:
            return
        destination = Path(name).resolve()
        root = Path(scan["path"]).resolve()
        if destination == root or root.is_dir() and destination.is_relative_to(root):
            raise ValueError("请将转换结果保存到原始输入目录之外")
        index, field = entries[entry]

        def run(_):
            assert_current(scan)
            with TemporaryDirectory(dir=destination.parent) as staged:
                temporary = Path(staged) / "checked.nc"
                result = export(scan["rows"][index], field, temporary, daily=period == periods[1])
                assert_current(scan)
                temporary.replace(destination)
            return result["groups"]

        self.work(run, lambda groups: self.show_progress(f"已导出 {groups} 个累计时间区间 · {destination.name}"))

    def review_new_independent_data(self, candidate):
        from .independent_review import apply, apply_many, fields, ordered_fields, review, review_pair
        from .recipe_trials import required

        scan = self.scan
        task = self.gated.get(tuple(candidate["task"].split(":", 1)))
        entries = {f"{fid} · {scan['rows'][index]['name']} · {field['name']}": fid
                   for index, fid, field in fields(scan, candidate)}
        if not entries:
            raise ValueError("该候选没有可复验的字段")
        if required(task):
            paths = []
            for index, fid, field in ordered_fields(scan, candidate, task):
                label = f"{scan['rows'][index]['name']} · {field['name']}"
                name, _ = QFileDialog.getOpenFileName(self, self.ui.tr(f"为 {label} 选择未外发的独立数据"))
                if not name:
                    return
                paths.append(name)
            answer = QMessageBox.question(self, self.ui.tr("确认独立观测"),
                self.ui.tr("这两份新文件仅用于本地复验。验收通过后，仅发送方案编号和验收统计供 DeepSeek 确认。继续？"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
            mock, key = self.mock.isChecked(), self.effective_api_key()
            model = dict(id=self.decision_model, name=discovery.MODELS[self.decision_model])

            def validate_pair(log):
                trial = dict(candidate, local_holdout_review=[])
                reports = review_pair(scan, trial, task, paths, model=model["id"])
                apply_many(scan, trial, task, reports)
                plan = dict(target_model=model, tasks=[dict(id=trial["task"], operation=task["action"],
                            allowed_recipes=trial["local_recipe_options"])])
                receipt = recommendations.finalize_recipes(plan, [trial], mock=mock, api_key=key, progress=log)
                return trial, receipt

            def reviewed_pair(result):
                if self.scan is not scan:
                    return
                trial, receipt = result
                candidate.update(trial)
                self.render_recommendations(dict(recommendations=list(self.recommendation_rows), mode="双源独立复验"))
                self.detail.appendPlainText(s.dump(dict(独立复验=trial["local_holdout_review"],
                                                        放行=trial["execution_release"], 最终推荐回执=receipt)))

            self.work(validate_pair, reviewed_pair)
            return
        entry, accepted = QInputDialog.getItem(self, self.ui.tr("独立复验"), self.ui.tr("选择要复验的字段"), list(entries), 0, False)
        if not accepted:
            return
        path, _ = QFileDialog.getOpenFileName(self, self.ui.tr("选择未用于推荐或外发的独立数据"))
        if not path:
            return
        answer = QMessageBox.question(self, self.ui.tr("确认独立数据来源"),
            self.ui.tr("确认这份资料的观测记录没有用于之前的推荐、调参或全量外发。该文件只用于本地复验。"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        def reviewed(report):
            if self.scan is not scan:
                return
            apply(scan, candidate, task, report)
            self.render_recommendations(dict(recommendations=list(self.recommendation_rows), mode="独立复验"))
            self.detail.appendPlainText(s.dump(dict(独立复验=report, 放行=candidate["execution_release"])))

        self.work(lambda _: review(scan, candidate, task, entries[entry], path), reviewed)

    def adjust_review_candidate(self, previous):
        from .independent_review import fields
        from .release_gate import assess

        options = {f"{option['id']} · {option['name']}": option for option in previous["local_recipe_options"]
                   if option["id"] != previous["id"]}
        if not options:
            raise ValueError("当前任务没有其他已登记的候选方案")
        name, accepted = QInputDialog.getItem(self, self.ui.tr("调整候选"), self.ui.tr("从已登记方案选择"), list(options), 0, False)
        if not accepted:
            return
        choice = options[name]
        candidate = dict(previous, **{key: choice[key] for key in ("id", "name", "steps", "description")})
        candidate.update(independent_required=True, local_holdout_review=[],
                         previous_independent_hashes=list(dict.fromkeys([
                             *previous.get("previous_independent_hashes", ()),
                             *(item["independent_sha256"] for item in previous.get("local_holdout_review", ())
                               if item.get("independent_sha256"))])),
                         previous_independent_periods=list(dict.fromkeys([
                             *(tuple(period) for period in previous.get("previous_independent_periods", ())),
                             *(tuple(item["independent_period"]) for item in previous.get("local_holdout_review", ())
                               if item.get("independent_period"))])))
        candidate.pop("final_verified_recommendation", None)
        candidate.pop("final_recommendation_origin", None)
        candidate["previous_independent_supports"] = [*previous.get("previous_independent_supports", ()),
            *(item["independent_support"] for item in previous.get("local_holdout_review", ())
              if item.get("independent_support"))]
        task = self.gated.get(tuple(candidate["task"].split(":", 1)))
        candidate["execution_release"] = assess(self.scan, candidate, task, fields(self.scan, candidate))
        rows = [candidate if row is previous else row for row in self.recommendation_rows]
        self.render_recommendations(dict(recommendations=rows, mode="候选已调整"))
        self.detail.appendPlainText(s.dump(dict(上一轮失败=previous["execution_release"], 新候选=choice["id"])))

    def review_source_document(self):
        scan = self.scan
        documents = list(dict.fromkeys(name for name, _ in scan.get("engineering_docs", ())))
        if not documents:
            raise ValueError("目前没有可复查的工程说明")
        name, ok = QInputDialog.getItem(self, self.ui.tr("复查工程说明"), self.ui.tr("选择原始文件"), documents, 0, False)
        if not ok:
            return
        actions = ["复查相关章节或页面", "提取观测表到本地 CSV"]
        if PurePosixPath(name).suffix.lower() == ".pdf":
            actions.append("查看 PDF 原页并确认原文")
        action, ok = self.ui.choice(self, "读取范围", "操作", actions, 0, False)
        if not ok:
            return
        section, ok = QInputDialog.getInt(self, self.ui.tr("读取范围"),
            self.ui.tr("PDF 页码、Word 表格号或段落批次、文本分页，从 1 开始"), 1, 1, 10000)
        if not ok:
            return
        root = Path(scan["path"])
        locator = name.removeprefix(root.name + "!/") if root.is_file() else name
        if root.is_file() and name == root.name:
            locator = ""
        extension = PurePosixPath(name).suffix.lower()

        def run(_):
            from . import document_evidence, file_tools
            assert_current(scan)
            if action == "查看 PDF 原页并确认原文":
                with file_tools.selected(root, locator) as (path, _, __):
                    image = document_evidence.render_original_page(path, section)
                assert_current(scan)
                return {"original_page": image}
            if action == "提取观测表到本地 CSV":
                with file_tools.selected(root, locator) as (path, _, __):
                    table = document_evidence.observation_table(path, section)
                assert_current(scan)
                return {"table": table}
            offset = section - 1
            if extension == ".docx":
                offset *= 20
            elif extension != ".pdf":
                offset *= 16384
            if extension in {".pdf", ".docx"}:
                with file_tools.selected(root, locator) as (path, _, __):
                    evidence = document_evidence.extract(path, extension, offset, prefer_outline=False)
            else:
                evidence = file_tools.inspect(root, "read_text", dict(path=locator, offset=offset))
            assert_current(scan)
            checks = document_evidence.cross_check(dict(scan, engineering_docs=[(name, evidence["text"])]))
            return {"evidence": evidence.get("evidence", []), "checks": checks}

        def reviewed(result):
            if "original_page" in result:
                self.verify_document_page(scan, name, section, result["original_page"])
                return
            if "table" in result:
                self.save_document_observations(scan, result["table"])
                return
            self.apply_document_review(scan, result["checks"])
            self.detail.appendPlainText(s.dump(dict(复核原文=name, **result)))
            self.show_progress("本地说明复查完成 · 查看检查记录及原文位置")

        self.work(run, reviewed)

    def review_runtime_dependencies(self):
        from .native_dependencies import verify_runtime_manifest

        scan, model = self.scan, self.decision_model
        filename, _ = QFileDialog.getOpenFileName(self, self.ui.tr("选择实际运行记录生成的依赖清单"), "", "JSON (*.json)")
        if not filename:
            return

        def run(_):
            with Path(filename).open("rb") as stream:
                content = stream.read(1024**2 + 1)
            if len(content) > 1024**2:
                raise ValueError("运行依赖清单超过可审核范围")
            return verify_runtime_manifest(scan, model, json.loads(content.decode("utf-8-sig")))

        def reviewed(checks):
            self.apply_document_review(scan, checks)
            self.detail.appendPlainText(s.dump(dict(运行时依赖复核=checks)))
            self.show_progress("已核对 ZIP 和依赖成员指纹 · 工程仍须通过目标模型的原生准入检查")
        self.work(run, reviewed)

    def verify_document_page(self, scan, name, section, png):
        from .document_evidence import cross_check

        dialog = QDialog(self)
        dialog.setWindowTitle(f"复核原件 · 第 {section} 页")
        dialog.resize(900, 750)
        layout = QVBoxLayout(dialog)
        image = QLabel()
        rendering = QPixmap()
        if not rendering.loadFromData(png, "PNG"):
            raise ValueError("原页无法显示")
        image.setPixmap(rendering)
        scroller = QScrollArea()
        scroller.setWidget(image)
        layout.addWidget(scroller, 1)
        text = QPlainTextEdit()
        self.ui.hint(text, "逐字填写原页中已核对的单位、时区、变量说明或引用")
        text.setMaximumHeight(95)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        self.ui.refresh(dialog)
        if not dialog.exec() or not text.toPlainText().strip():
            return
        if self.scan is not scan:
            return
        assert_current(scan)
        observed = text.toPlainText().strip()
        if len(observed) > 4000:
            raise ValueError("只需记录本次核对的原文片段")
        audit = cross_check(dict(scan, engineering_docs=[(name, observed)]))
        for item in audit:
            item["verified_original_page"] = section
        self.apply_document_review(scan, audit)
        self.detail.appendPlainText(s.dump(dict(复核原件=name, 页码=section, 原页抄录=observed, 核对=audit)))

    def apply_document_review(self, scan, updates):
        from .release_gate import assess, resolve_field, task_fields

        if self.scan is not scan or not updates:
            return
        def identity(record):
            return tuple(record.get(key) for key in ("document", "check", "reference", "data", "variable"))
        merged = {identity(record): record for record in scan.get("document_evidence_checks", ())}
        merged.update({identity(record): record for record in updates})
        scan["document_evidence_checks"] = list(merged.values())
        for recommendation in self.recommendation_rows:
            if "execution_release" not in recommendation or recommendation.get("field_workflow"):
                continue
            fields = [(index, fid, field) for index, name, fid in
                      task_fields({"fields": recommendation.get("execution_fields", ())})
                      if (field := resolve_field(scan["rows"][index], index, name, fid))]
            task = self.gated.get(tuple(recommendation["task"].split(":", 1)))
            recommendation["execution_release"] = assess(scan, recommendation, task, fields)
        self.render_recommendations(dict(recommendations=list(self.recommendation_rows), mode="本地复核"))

    def save_document_observations(self, scan, table):
        import csv
        location, _ = QFileDialog.getSaveFileName(self, self.ui.tr("保存复查用观测表"), self.ui.tr("观测表.csv"), "CSV (*.csv)")
        if not location:
            return
        destination, source = Path(location).resolve(), Path(scan["path"]).resolve()
        if destination == source or source.is_dir() and destination.is_relative_to(source):
            raise ValueError("请将提取表保存到本次输入目录之外")
        with destination.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(table)
        self.show_progress("已保存观测表 · 可转入 CSV 核验")
        proceed = QMessageBox.question(self, self.ui.tr("转入表格核验"),
            self.ui.tr("已经保存原表日期、表头、单位和数值。确认表格结构后，是否用 CSV 流程开始核验这份观测表？"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if proceed == QMessageBox.StandardButton.Yes:
            self.path.setText(str(destination))
            self.scan_now()

    def replay_grid(self):
        from .grid_replay import replay
        import json
        if self.thread is not None or self.auto_run or self.recommendation_review_busy:
            raise ValueError("请等待输入检查完成。")
        if not self.scan or self.decision_model != "data_only" or self.conversion_only.isChecked():
            raise ValueError("请先在仅数据处理模式下扫描原网格。")
        if self.result:
            raise ValueError("请先保存当前结果。")
        path=QFileDialog.getOpenFileName(self,self.ui.tr("选择已冻结的分块执行记录"),"","JSON (*.json)")[0]
        if not path:return
        receipt=json.loads(Path(path).read_text(encoding="utf8"))
        scan=self.scan
        self.selected_recommendations=[]
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix="replay-")
        folder=Path(self.run_temp.name)
        self.record_step("冻结方案复验","执行已记录的算法图并比对全量数值摘要，不参与当前方案排名。")
        self.work(lambda log:replay(scan,receipt,folder,log), lambda result:self.show_result(result,"data_only"))

    def continue_recommendations(self):
        if self.recommendation_review_busy or self.thread is not None:
            raise ValueError('后台检查和补充推荐尚未完成，请稍候。')
        if self.decision_model == 'modflow6':
            from .modflow6 import execute
            scan, prepared = self.scan, self.modflow_prepared
            if not scan or not prepared:
                raise ValueError('请先核验 MODFLOW 6 输入')
            self.tabs.setCurrentIndex(2)
            self.export_button.setEnabled(False)
            self.result = None
            self.result_cards.reset('正在生成并核验地下水模型原生输入…', processing=True)
            solve = self.modflow_solve.isChecked()
            self.work(lambda log: execute(scan, prepared, log, solve=solve),
                      lambda result: self.show_result(result, 'modflow6'), experiment_model='modflow6')
            return
        if self.conversion_only.isChecked():
            self.execute_conversion_only()
            return
        if (hint:=self.graph_selection_hint()):
            raise ValueError(hint)
        from .release_gate import require
        selected=[row for row,check in zip(self.recommendation_rows,self.recommendation_checks)
                  if check is not None and check.isChecked()]
        if (any(row.get("field_workflow") for row in selected) and any(row.get("starting_proposal") for row in selected)):
            raise ValueError("请分别执行字段算法链和 WRF 搜索起点；后者需要独立的留出评分。")
        if (self.wrf_gap_only() and getattr(self,'wrf_starting_options',None) is not None
                and not any(row.get("field_workflow") for row in selected)):
            if not selected:raise ValueError('请选择至少一个已评分的搜索起点')
            require(selected,allow_search=True)
            known={option['id']:option for option in self.wrf_starting_options['options']}
            if any(row['id'] not in known or row['graph']!=known[row['id']]['graph'] for row in selected):
                raise ValueError('搜索起点与当前准备记录不一致，请重新检查输入')
            self.selected_recommendations=selected
            self.run_wrf_public_search(selected)
            return
        if not selected:
            if self.wrf_gap_only():
                self.prepare_wrf_public_search()
                return
            if self.original_background_ready():
                if (self.scan or {}).get("research_tasks",{}).get(self.decision_model):
                    self.selected_recommendations=[]
                    self.tabs.setCurrentIndex(2)
                    self.execute_selected()
                else:
                    if not self.component_confirmation_ready():self.require_engineering_checks()
                    self.execute_original()
                return
            raise ValueError("请至少勾选一个推荐方案")
        assert_current(self.scan)
        require(selected, allow_search=True)
        engineering=[row for row in selected if row["steps"] and row["steps"][0].startswith("engineering.")]
        if engineering and len(engineering)!=len(selected):
            raise ValueError("原版整包工程和逐项寻优请分开选择")
        if engineering:self.require_engineering_checks()
        self.selected_recommendations=selected
        self.engineering_continuation=bool(engineering)
        self.ui.text(self.execute_button, "继续原版工程核验与处理" if self.engineering_continuation else "确认并执行本地处理")
        task_ids={row["task"] for row in selected}
        local_task=(self.prepared or {}).get("decision_candidate")
        if not engineering and len(task_ids)==1:
            cid,operation=next(iter(task_ids)).split(":")
            task=self.gated.get((cid,operation))
            if operation=="fusion" and task and "state" in task:
                self.prepared=task["state"]
                self.prepared["decision_candidate"]=cid
                local_task=cid
        seeds=list(dict.fromkeys(step for row in selected if row["task"]==f"{local_task}:fusion"
                                 for step in row["steps"] if step in s.ALGORITHMS))
        self.alg.setText(",".join(seeds))
        self.plan_reply=dict(algorithms=seeds,recommendations=selected)
        self.alg.hide()
        self.execute_button.hide()
        self.tabs.setCurrentIndex(2)
        self.execute_now()

    def filter_members(self):
        if self.scan:
            self.page_number=0
            self.fill_page()

    def fill_page(self):
        self.table.blockSignals(True)
        start=self.page_number*120
        self.display=[i for i,r in enumerate(self.scan["rows"]) if self.show_all.isChecked() or r["format"]!="其他"]
        visible=self.display[start:start+120]
        self.visible=visible
        self.table.setRowCount(len(visible))
        for j,i in enumerate(visible):
            row=self.scan["rows"][i]
            check=QTableWidgetItem("")
            check.setFlags(Qt.ItemFlag.ItemIsUserCheckable|Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsSelectable)
            check.setCheckState(Qt.CheckState.Checked if i in self.selected else Qt.CheckState.Unchecked)
            self.table.setItem(j,0,check)
            self.table.setItem(j,1,QTableWidgetItem(row["name"]))
            self.table.setItem(j,2,QTableWidgetItem(row["format"]))
            role=QComboBox()
            role.addItems(s.ROLES)
            role.setCurrentText(self.selected.get(i,row["roles"][0] if len(row["roles"])==1 else "primary"))
            role.currentTextChanged.connect(lambda r,j=j:self.selection_changed(self.table.item(j,0)))
            self.table.setCellWidget(j,3,role)
        self.table.blockSignals(False)
        self.ui.text(self.page_label, f"{self.page_number+1} / {max(1,(len(self.display)+119)//120)} 页 · {len(self.display)} 个数据成员")
        if self.scan.get('on_demand') and self.scan.get('shallow'):
            count=len(self.scan.get('file_cards', ()))
            self.ui.text(self.page_label, f"已采集 {count} 个文件的结构信息，等待 DeepSeek 判断类型")

    def paginate(self,delta):
        if self.scan and 0<=self.page_number+delta<max(1,(len(self.display)+119)//120):
            self.page_number+=delta
            self.fill_page()

    def selection_changed(self,item):
        if not item or item.column()!=0: return
        j=item.row()
        i=self.visible[j]
        if item.checkState()==Qt.CheckState.Checked: self.selected[i]=self.table.cellWidget(j,3).currentText()
        else: self.selected.pop(i,None)
        self.reset_target()

    def inputs(self):
        if not self.scan: raise ValueError("请先扫描")
        if not self.selected: raise ValueError("请勾选要处理的数据")
        return self.scan,sorted(self.selected.items()),self.mode.currentData(),self.profile(),self.role.currentText(),self.fmt.currentText()

    def show_suggestions(self):
        if not self.scan: raise ValueError("请先扫描")
        self.local.setPlainText(s.dump(s.suggest(self.scan,self.profile(),self.role.currentText(),self.fmt.currentText())))

    def check_now(self):
        args=self.inputs()
        variable,unit,temporal=self.variable.text().strip(),self.unit.text().strip(),self.temporal.currentText()
        config=self.config.text().strip()
        if args[2]=="fusion" and not self.purpose.text().strip(): raise ValueError("请填写明确的融合用途")
        purpose=self.purpose.text().strip()
        def run(_):
            import hashlib
            raw=Path(config).read_bytes() if args[2]=="native" and config else b"{}"
            cfg=raw.decode("utf-8-sig")
            state, report=s.prepare(*args,variable,unit,temporal,cfg)
            state["purpose"]=purpose
            return state,report,hashlib.sha256(raw).digest() if args[2]=="native" else None
        def finish(value):
            self.prepared,report,self.config_fingerprint=value
            self.local.setPlainText(s.dump(report))
        self.work(run,finish)

    def check_config(self):
        if self.mode.currentData()=="native" and self.config_fingerprint is not None:
            import hashlib
            path=Path(self.config.text().strip())
            if hashlib.sha256(path.read_bytes()).digest()!=self.config_fingerprint:
                self.reset_target()
                raise ValueError("本地工程配置已变化，请重新核验和审核")

    def make_preview(self,stage):
        self.check_config()
        alignment=[(key,task) for key,task in self.gated.items() if task["action"]!="fusion"]
        native_field_plan = (self.prepared and self.prepared.get("mode") == "native"
                             and self.scan.get("_model_preprocessing_permission") is not None)
        if stage=="plan" and alignment and not native_field_plan and not (self.prepared and self.prepared.get("decision_candidate")):
            assert_current(self.scan)
            from .manual_workflows import extend_plan
            brief = dict(stage="algorithm",tasks=[
                dict(candidate=key[0],operation=key[1],methods=task.get("methods",["spatial.regrid.conservative"]))
                for key,task in alignment])
            self.approved=s.preview(extend_plan(brief, self.scan, checked=alignment), Path(self.task.name)/"algorithm.json")
            self.body.setPlainText(self.approved.body.decode("utf8"))
            self.advice.clear()
            self.tabs.setCurrentWidget(self.review_page)
            return
        if stage=="plan":
            scan,selected,mode,profile,role,fmt=self.inputs()
            assert_current(scan)
            if mode=="fusion" and not (self.prepared and (self.prepared.get("decision_candidate"),"fusion") in self.gated):
                raise ValueError("先在首页确认发送，待融合建议通过本地核验后再请求算法")
            req=next((r for r in (profile or {}).get("inputs",[]) if r["name"]==role),None)
            brief=s.planning_summary(scan,selected,mode,"NetCDF" if mode=="fusion" else fmt,req)
            if self.prepared and "eligible" in self.prepared:
                brief["allowed_algorithms"]=[v for v in brief["allowed_algorithms"] if v["id"] in self.prepared["eligible"]]
            from .manual_workflows import extend_plan
            brief = extend_plan(brief, scan, selected, variable=self.variable.text().strip())
            self.plan_reply=None
            self.alg.clear()
        else:
            if not self.result: raise ValueError("请先执行并通过本地输出检查")
            if "original_archive" in self.result:
                raise ValueError("原版工程流程的核验与缺项见导出 ZIP 内的工程报告")
            assert_current(self.scan)
            brief=s.review_summary(self.result)
            self.review_reply=None
        self.approved=s.preview(brief,Path(self.task.name)/f"{stage}.json")
        self.body.setPlainText(self.approved.body.decode("utf8"))
        self.advice.clear()
        self.tabs.setCurrentWidget(self.review_page)

    def send_now(self):
        self.check_config()
        if not self.approved: raise ValueError("请先生成预览")
        assert_current(self.scan)
        approved=self.approved
        self.approved=None
        mock=self.mock.isChecked()
        def finish(reply):
            if approved.stage in {"plan", "algorithm"}:
                self.plan_reply=reply
                self.ui.hint(self.alg, "确认后填写（可留空）：" + "，".join(reply["algorithms"]))
            elif approved.stage=="review": self.review_reply=reply
            self.advice.setPlainText(s.dump(reply))
            if reply.get("field_workflows"):
                self.render_recommendations(dict(recommendations=reply["field_workflows"]))
                self.tabs.setCurrentIndex(1)
        key=self.effective_api_key()
        scan=self.scan
        def send_and_verify(log):
            reply=s.send(approved,approved.digest,mock,api_key=key,on_progress=log)
            if reply.get("field_workflows"):
                from .field_workflows import verify
                provider=None if mock else s.prepared_graph_provider(key, log)
                verify(scan, reply["field_workflows"], provider=provider, progress=log)
            return reply
        self.work(send_and_verify,finish)

    def execute_now(self):
        if self.wrf_gap_only() and not self.selected_recommendations:
            self.prepare_wrf_public_search()
            return
        if not self.selected_recommendations and self.scan and self.scan.get("research_tasks",{}).get(self.decision_model):
            if not self.wrf_gap_only():
                self.tabs.setCurrentIndex(2)
            self.execute_selected()
            return
        if any(row.get("field_workflow") for row in self.selected_recommendations):
            self.execute_selected()
            return
        if self.engineering_continuation or (not self.selected_recommendations and self.original_background_ready()):
            self.execute_original()
            return
        if self.selected_recommendations:
            self.execute_selected()
            return
        self.check_config()
        if not self.prepared: raise ValueError("请先按需深读并完成本地核验")
        assert_current(self.scan)
        raw_alg_text = self.alg.text().strip()
        if raw_alg_text and self.prepared["mode"] != "fusion":
            from .manual_workflows import explicit_entry, extend_plan
            from .field_workflows import verify
            from .selected_processing import run
            scan, selected, mode, profile, _, fmt = self.inputs()
            brief = s.planning_summary(scan, selected, mode, fmt)
            task = extend_plan(brief, scan, selected, variable=self.variable.text().strip())["field_workflow_tasks"][0]
            row = explicit_entry(raw_alg_text, task)
            if self.run_temp is not None:
                self.run_temp.cleanup()
            self.run_temp = TemporaryDirectory(dir=self.task.name, prefix="workflow-")
            folder = Path(self.run_temp.name)
            model = (profile or {}).get("id")
            self.result = self.approved = self.review_reply = None
            self.export_button.setEnabled(False)
            self.result_cards.reset("正在验证并执行所选算法链…", processing=True)
            def run_manual(log):
                verify(scan, [row], progress=log)
                if not row.get("field_trial_passed"):
                    raise ValueError(row["description"])
                bound = dict(route="field_workflow", workflow=row, recipes=[], quantity=row["scope"]["variable"],
                             target_format=fmt if fmt in s.EXPORTS else None)
                return run(scan, [(task["id"], bound)], folder, progress=log, model_id=model)
            self.work(run_manual, lambda value: self.show_result(value, model), experiment_model=model)
            return
        if raw_alg_text.startswith("{"):
            import json
            confirmed = [json.loads(raw_alg_text)]
        else:
            confirmed = [x.strip() for x in raw_alg_text.replace("，", ",").split(",") if x.strip()]
        allowed_codes = set((self.plan_reply or {}).get("algorithms", [])) | set(state_algos := ((self.prepared or {}).get("eligible") or []))
        if any(isinstance(entry, str) and entry not in allowed_codes for entry in confirmed):
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.algorithms.port_contracts import is_executable_plugin
            reg = platform_registry()
            for entry in confirmed:
                if isinstance(entry, dict):
                    continue
                parts = [p.strip() for p in entry.replace("→", "->").split("->") if p.strip()] if ("->" in entry or "→" in entry) else [entry]
                for aid in parts:
                    if aid in allowed_codes or aid in {"spatial.idw", "spatial.residual_idw", "spatial.blend"}:
                        continue
                    try:
                        p = reg.get(aid)
                    except KeyError as exc:
                        raise ValueError(f"未知算法 {aid}；请填写已登记的可执行算子或推荐组合") from exc
                    if not is_executable_plugin(p.spec, p):
                        raise ValueError(f"算法 {aid} 当前不可执行")
        if self.run_temp is not None: self.run_temp.cleanup()
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix="run-")
        folder=Path(self.run_temp.name)
        self.result=self.review_reply=self.approved=None
        self.export_button.setEnabled(False)
        self.set_candidate_options(None)
        self.result_cards.reset("正在本地处理，请稍候…",processing=True)
        self.record_step('本地处理','正在执行已确认的处理流程')
        self.report_milestone('正在本地处理…')
        state=self.prepared
        model=(state.get("profile") or {}).get("id")
        self.work(lambda log:s.run(state,folder,confirmed,log),lambda value:self.show_result(value,model), experiment_model=model)

    def prepare_wrf_public_search(self):
        from .wrf_station_gap import prepare
        assert_current(self.scan)
        self.tabs.setCurrentIndex(1)
        task=self.scan['research_tasks'][self.decision_model][0].get('request')
        if not isinstance(task,dict):
            self.ui.text(self.recommendation_status, 'WRF 站点任务缺少输入声明，请重新检查数据。')
            self.search_button.setEnabled(True)
            return
        self.wrf_nomination_running=True
        self.wrf_starting_options=None
        self.wrf_nomination_view.clear()
        self.wrf_nomination_view.show()
        self.recommendation_review_busy=True
        self.search_button.setEnabled(False)
        self.ui.text(self.recommendation_status, '公共平台正在核验数据、隔离留出站点，并评分搜索起点…')
        # The workspace owner cleans this preparation with the rest of the task.
        import uuid
        folder=Path(self.task.name)/('wrf-options-'+uuid.uuid4().hex)
        def finish(value):
            self.recommendation_review_busy=False
            self.wrf_nomination_running=False
            if not value.get('options'):
                self.ui.text(self.recommendation_status, '小样本推荐流程未完成。')
                self.ui.append_progress(self.wrf_nomination_view, str(value.get('reason') or self.ui.tr('未获得可评分的搜索起点。')))
                self.ui.text(self.search_button, '重新开始小样本推荐')
                self.search_button.setEnabled(True)
                return
            self.wrf_starting_options=value
            self.wrf_nomination_view.hide()
            rows=[]
            for option in value['options']:
                steps=[node['algorithm'] for node in option['graph']['nodes']] or ['spatial.source']
                reason=(option['reason']+f"。开发站点 RMSE {option['metrics']['RMSE']:.4g} K、MAE {option['metrics']['MAE']:.4g} K。"
                    '这只是搜索起点；继续后由公共变异和独立留出复核，不保证收益。')
                rows.append(dict(id=option['id'],task='wrf:search',steps=steps,graph=option['graph'],
                    scope=dict(variable=value['request']['variable']),reason=reason,
                    name=recommendations.recipe_name(steps),description=option['origin']+' · 已通过开发队列真实执行',
                    execution_release=dict(status='released',members=[]),recommendation_origin='public_prepared_graph',starting_proposal=True))
            self.render_recommendations(dict(recommendations=rows))
            self.ui.text(self.search_button, '以所选起点开始平台变异搜索')
            self.ui.text(self.recommendation_status, f'公共平台已评分 {len(rows)} 个起点；请选择后继续。最终留出站点未用于推荐和选型。')
        key=self.effective_api_key();mock=self.mock.isChecked();scan=self.scan
        self.work(lambda log:prepare(scan,task,folder,log,api_key=key,mock=mock),finish)

    def run_wrf_public_search(self,selected):
        from .research_dispatch import run
        assert_current(self.scan)
        entry=self.scan['research_tasks'][self.decision_model][0]
        task=dict(entry['request'],input_sha256=self.wrf_starting_options['inventory']['input_sha256'],
            development_agent_audit=self.wrf_starting_options.get('fusion_agent_audit'),
            recommended_graphs=[dict(id=row['id'],graph=row['graph'],scope=row['scope'],reason=row['reason']) for row in selected])
        if self.run_temp is not None:self.run_temp.cleanup()
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix='wrf-public-')
        folder=Path(self.run_temp.name)
        self.tabs.setCurrentIndex(2)
        self.result_cards.reset('正在执行公共变异搜索；真实评价后冻结，并复核留出站点…',processing=True)
        self.set_candidate_options(None)
        self.export_button.setEnabled(False)
        self.work(lambda log:run(self.scan,[dict(entry,request=task)],folder,log),
            lambda value:self.show_result(value,self.decision_model), experiment_model=self.decision_model)

    def execute_selected(self):
        if any(row.get("model_preprocessing_approval") for row in self.selected_recommendations):
            self.check_config()
        if self.wrf_gap_only() and not any(row.get("field_workflow") for row in self.selected_recommendations):
            if getattr(self,'wrf_starting_options',None) is None:
                self.prepare_wrf_public_search()
            elif self.selected_recommendations:
                self.run_wrf_public_search(self.selected_recommendations)
            else:
                raise ValueError('请选择已评分的搜索起点')
            return
        from .selected_processing import run
        from .release_gate import blocked_inputs, require, record_scoped_blocks, scoped_blocks
        from .station_recommendation import incompatible_search_seed
        assert_current(self.scan)
        require(self.selected_recommendations, allow_search=True)
        blocks=scoped_blocks(self.recommendation_rows)
        exclusions=blocked_inputs(self.recommendation_rows,blocks)
        self.alg.hide()
        self.execute_button.hide()
        recipes={}
        verified_alignments={}
        selected_workflows = []
        for row in self.selected_recommendations:
            if row.get("field_workflow"):
                bound = self.gated.get(tuple(row["task"].split(":", 1)), {})
                fmt = bound.get("target_format")
                if row["task"].startswith("manual:") and self.mode.currentData() != "fusion":
                    fmt = self.fmt.currentText() if self.fmt.currentText() in s.EXPORTS else None
                selected_workflows.append((row["task"], dict(route="field_workflow", recipes=[], workflow=row,
                                                              quantity=row["scope"]["variable"], target_format=fmt)))
                continue
            recipes.setdefault(row["task"],[]).append([] if row.get('graph') is not None else row["steps"])
            for report in row.get("local_holdout_review", ()):
                if report.get("basis") == "joint_recipe_acceptance_passed" and report.get("alignment"):
                    verified_alignments[row["task"]] = report["alignment"]
                    break
        tasks=[(task_id,dict(self.gated[tuple(task_id.split(":",1))],recipes=steps,
                             autonomous_recommendation=any(r.get('autonomous_recommendation') for r in self.selected_recommendations if r['task']==task_id),
                             allow_grouped_regime_mutation=any(r.get('allow_grouped_regime_mutation') for r in self.selected_recommendations if r['task']==task_id),
                             autonomous_variables=[r.get('scope',{}).get('variable') for r in self.selected_recommendations if r['task']==task_id],
                             station_graph_time_matching=list(dict.fromkeys(r['time_matching'] for r in self.selected_recommendations
                                 if r['task']==task_id and r.get('graph') is not None and r.get('time_matching'))),
                             recommended_graphs=[dict(id=r['id'],graph=r.get('requested_graph', r['graph']),scope=r.get('scope') or {'variable':self.gated[tuple(task_id.split(":",1))]['quantity']},reason=r.get('reason',''),
                                                      **({'alignment':r['alignment']} if r.get('alignment') else {}))
                                 for r in self.selected_recommendations if r['task']==task_id and r.get('graph') is not None
                                 and not r.get('field_workflow')
                                 and not incompatible_search_seed(r, self.gated[tuple(task_id.split(":",1))])],
                             recommendation_origin=next((r.get("recommendation_origin","confirmed_registered_recipe") for r in self.selected_recommendations if r["task"]==task_id),"confirmed_registered_recipe"),
                             verified_recipe_alignment=verified_alignments.get(task_id),
                             enable_dynamic_regime=self.dynamic_regime_check.isChecked(),
                             runtime_fields=list(dict.fromkeys(
                                 field for row in self.selected_recommendations if row["task"] == task_id
                                 for field in row.get("execution_fields", ())))))
               for task_id,steps in recipes.items()]
        tasks.extend(selected_workflows)
        if self.run_temp is not None:
            self.run_temp.cleanup()
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix="selected-")
        folder=Path(self.run_temp.name)
        scan,model_id=self.scan,self.decision_model
        self.result=self.review_reply=self.approved=None
        self.export_button.setEnabled(False)
        self.set_candidate_options(None)
        key=self.effective_api_key()
        mock=self.mock.isChecked()
        if self.wrf_gap_only() and not tasks:
            self.wrf_nomination_running=True
            self.recommendation_cards_view.hide()
            self.wrf_nomination_view.clear()
            self.wrf_nomination_view.setProperty("_ui_prose", False)
            self.ui.append_progress(self.wrf_nomination_view, '正在本地配对 WRF 网格和站点观测，划分训练、开发和最终留出。')
            self.wrf_nomination_view.show()
            self.tabs.setCurrentIndex(1)
            self.ui.text(self.search_button, '正在分析小样本…')
            self.search_button.setEnabled(False)
            mode = '模拟模式，未调用真实 DeepSeek。' if mock else '将调用 DeepSeek 分析训练小样本。' if key else '未配置 DeepSeek 密钥，本次只能核对本地单源。'
            self.ui.text(self.recommendation_status, mode)
            self.report_milestone(mode)
            self.result_cards.reset('等待 DeepSeek 提名和本地评分…',processing=True)
        else:
            self.result_cards.reset("正在执行已核验方案并生成结果，请稍候…",processing=True)
            self.record_step('本地处理','正在执行已核验的处理方案')
            self.report_milestone('正在本地处理…')
        enable_regime=self.dynamic_regime_check.isChecked()
        def perform(log):
            result=record_scoped_blocks(
                run(scan,tasks,folder,progress=log,model_id=model_id,api_key=key,mock=mock,
                    **({'runtime_exclusions':exclusions} if exclusions else {})),blocks)
            if enable_regime and isinstance(result,dict) and not result.get('dynamic_regime_report'):
                extracted=self._extract_regime_inputs_from_result(result)
                if extracted is not None:
                    try:
                        X_obs,predictions,y_true,block_ids=extracted
                        result['dynamic_regime_report']=self.run_dynamic_regime_on_arrays(
                            X_obs,predictions,y_true,block_ids,
                            variable=result.get('variable','target'),progress=log)
                    except Exception as exc:
                        result['dynamic_regime_note']=f'动态条件分群未触发：{exc}'
            return result
        self.work(perform, lambda value:self.show_result(value,model_id), experiment_model=model_id)

    def execute_original(self):
        from .release_gate import blocked_inputs, require, record_scoped_blocks, runtime_selection, scoped_blocks
        if not self.scan or not self.decision_model:
            raise ValueError("请先在首页选择目标模型并扫描工程")
        assert_current(self.scan)
        selected=tuple(self.selected_recommendations)
        require(selected, allow_search=True)
        if not selected and not self.component_confirmation_ready():
            self.require_engineering_checks()
        blocks=scoped_blocks(self.recommendation_rows)
        prior_exclusions=blocked_inputs(self.recommendation_rows,blocks)
        self.tabs.setCurrentIndex(2)
        self.alg.hide()
        self.execute_button.hide()
        if self.run_temp is not None:
            self.run_temp.cleanup()
        self.run_temp=TemporaryDirectory(dir=self.task.name,prefix="original-")
        folder=Path(self.run_temp.name)
        scan,model=self.scan,self.decision_model
        self.result=self.review_reply=self.approved=None
        self.export_button.setEnabled(False)
        self.set_candidate_options(None)
        self.result_cards.reset("正在生成原版工程输出包…",processing=True)
        self.record_step('本地处理','正在准备工程数据和输出包')
        self.report_milestone('正在生成工程输出包…')
        self.show_progress('已接收所选方案；正在准备工程数据。推荐能否作为搜索初始图，仍须真实契约检查；结果仅为预算内最佳。')
        key=self.effective_api_key()
        def perform(log):
            accepted,review,excluded,events=runtime_selection(scan,selected,folder)
            exclusions=[*prior_exclusions,*excluded]
            result = s.run_original_workbench(scan,model,folder,
                lambda msg:log(msg if isinstance(msg,str) else "正在核验原版候选与质量…"), recommendations=accepted,api_key=key,
                **({'runtime_exclusions':exclusions} if exclusions else {}))
            result["input_runtime_checks"] = review
            return record_scoped_blocks(result,[*blocks,*events])
        self.work(perform, lambda value:self.show_result(value,model), experiment_model=model)

    def _extract_regime_inputs_from_result(self, result):
        """Build observable feature table, sealed candidate predictions, targets, and blocks from *-evaluation.npz."""
        if not isinstance(result, dict):
            return None
        from io import BytesIO
        import numpy as np
        import pandas as pd

        eval_blobs = []
        for name, raw in result.get("files", []):
            if name.endswith("-evaluation.npz"):
                eval_blobs.append((name, raw))
        if len(eval_blobs) < 2 and self.run_temp is not None:
            temp_dir = Path(self.run_temp.name)
            for p in sorted(temp_dir.rglob("*-evaluation.npz")):
                eval_blobs.append((p.stem, p.read_bytes()))
        if len(eval_blobs) < 2:
            return None

        base_ref = None
        base_coords = None
        preds = {}
        for name, raw in eval_blobs:
            with np.load(BytesIO(raw)) as npz:
                if "prediction" not in npz or "reference" not in npz or "reference_coordinates" not in npz:
                    continue
                pred = np.asarray(npz["prediction"], dtype=float)
                ref = np.asarray(npz["reference"], dtype=float)
                coords = np.asarray(npz["reference_coordinates"], dtype=float)
                test_ids = np.asarray(npz["test_ids"]) if "test_ids" in npz else np.arange(ref.shape[1])
                if pred.shape != ref.shape or len(test_ids) == 0:
                    continue
                if base_ref is None:
                    base_ref = (ref, coords, test_ids)
                elif not np.array_equal(coords, base_ref[1]) or pred.shape != base_ref[0].shape:
                    continue
                cid = name.rsplit("-evaluation", 1)[0].split("/")[-1]
                preds[cid] = pred[:, test_ids]
        if base_ref is None or len(preds) < 2:
            return None
        ref, coords, test_ids = base_ref
        y_mat = ref[:, test_ids]
        mask = np.isfinite(y_mat)
        for p_mat in preds.values():
            mask &= np.isfinite(p_mat)
        if int(mask.sum()) < 24:
            return None
        n_t, n_s = y_mat.shape
        lat_grid = np.broadcast_to(coords[test_ids, 1][None, :], (n_t, n_s))[mask]
        lon_grid = np.broadcast_to(coords[test_ids, 0][None, :], (n_t, n_s))[mask]
        time_grid = np.broadcast_to(np.arange(n_t, dtype=float)[:, None], (n_t, n_s))[mask]
        flat_preds = {k: v[mask] for k, v in preds.items()}
        pred_stack = np.vstack(list(flat_preds.values()))
        X_obs = pd.DataFrame({
            "latitude": lat_grid,
            "longitude": lon_grid,
            "time_step": time_grid,
            "pred_mean": np.mean(pred_stack, axis=0),
            "pred_spread": np.std(pred_stack, axis=0),
        })
        lat_med = float(np.median(lat_grid))
        lon_med = float(np.median(lon_grid))
        t_block = (time_grid >= float(np.median(time_grid))).astype(int)
        s_block = ((lat_grid >= lat_med).astype(int) * 2) + (lon_grid >= lon_med).astype(int)
        block_ids = np.array([f"T{tb}_S{sb}" for tb, sb in zip(t_block, s_block)])
        y_true = y_mat[mask]
        return X_obs, flat_preds, y_true, block_ids

    def run_dynamic_regime_on_arrays(self, X_obs, predictions, y_true, block_ids, *, variable="precipitation", task_id="regime:partition", progress=None):
        key = self.effective_api_key()
        mock = self.mock.isChecked() or not key
        return recommendations.recommend_regime_plan(
            X_obs,
            predictions,
            y_true,
            block_ids,
            task_id=task_id,
            variable=variable,
            mock=mock,
            api_key=key or None,
            progress=progress,
        )

    def run_dynamic_regime_tool(self):
        extracted = self._extract_regime_inputs_from_result(self.result)
        if extracted is not None:
            X_obs, predictions, y_true, block_ids = extracted
            variable = (self.result.get("variable") if isinstance(self.result, dict) else None) or "target"
            def job(log):
                return self.run_dynamic_regime_on_arrays(X_obs, predictions, y_true, block_ids, variable=variable, progress=log)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, self.ui.tr("选择包含可算特征、候选预测列与真值列的评估表"), "", "Tabular (*.csv *.parquet)"
            )
            if not path:
                return
            import pandas as pd
            frame = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path)
            if len(frame) < 20 or len(frame.columns) < 4:
                raise ValueError("评估表至少需要观测特征、真值列、分块列及至少两列候选预测值")
            cols = list(frame.columns)
            y_col, ok = QInputDialog.getItem(self, self.ui.tr("动态条件分群"), self.ui.tr("选择真值列（y_true）"), cols, 0, False)
            if not ok:
                return
            b_col, ok = QInputDialog.getItem(self, self.ui.tr("动态条件分群"), self.ui.tr("选择独立分块列（block_id）"), cols, min(1, len(cols)-1), False)
            if not ok:
                return
            pred_text, ok = QInputDialog.getText(
                self, self.ui.tr("动态条件分群"), self.ui.tr("输入至少两列候选算法预测列名（逗号分隔）")
            )
            if not ok or not pred_text.strip():
                return
            pred_cols = [c.strip() for c in re.split(r"[,，\s]+", pred_text.strip()) if c.strip()]
            if len(pred_cols) < 2 or any(c not in frame.columns for c in pred_cols):
                raise ValueError("请指定至少两列存在于表中的候选预测列")
            feat_cols = [c for c in cols if c not in {y_col, b_col, *pred_cols}]
            if not feat_cols:
                raise ValueError("除真值、分块和预测列外，至少需要一个可在线计算的观测特征列")
            X_obs = frame[feat_cols].copy()
            predictions = {c: frame[c].to_numpy(dtype=float) for c in pred_cols}
            y_true = frame[y_col].to_numpy(dtype=float)
            block_ids = frame[b_col].to_numpy()
            def job(log):
                return self.run_dynamic_regime_on_arrays(X_obs, predictions, y_true, block_ids, variable=y_col, progress=log)

        def done(report):
            if isinstance(self.result, dict):
                self.result["dynamic_regime_report"] = report
                check = output_review.describe_output(self.result, self.profiles.get(self.decision_model))
                items = output_review.cards(self.result, check)
                summaries = output_review.selection_summaries(items, self.result.get("failed_tasks", []), self.selected_recommendations, result=self.result)
                self.result_cards.render(items, check, summaries=summaries)
                self.result_cards.update_check(check)
            self.detail.appendPlainText(s.dump(dict(动态条件分群三方对照=report)))
            self.show_progress(f"动态条件分群三方对照完成 · 判定：{report.get('verdict')}")

        self.work(job, done)

    def retry_experiment_archive(self):
        self.experiment_archive.retry(self.archive_notice.emit)

    @Slot(str)
    def show_archive_notice(self, message):
        if message != self.archive_last_notice or message.startswith("已上传"):
            self.log_event(message)
        self.archive_last_notice = message

    def archive_experiment(self, result, model, *, error=None):
        try:
            if self.experiment_archive.enqueue(result, model, error=error):
                self.retry_experiment_archive()
        except (OSError, ValueError, TypeError):
            self.show_archive_notice("无法保存本次 GitHub 运行记录，请检查本机记录目录。")

    def show_result(self, result, model_id):
        self.archive_experiment(result, model_id)
        self.record_step('本地处理','已取得执行结果，正在核对输出与未完成项')
        self.report_milestone('已取得本地执行结果，正在核对输出。')
        if self.scan and self.scan.get('file_agent_audit'):
            result['file_inspection'] = self.scan['file_agent_audit']
        self.result=result
        from .issues import output
        self.present_issues(output(result))
        check=output_review.describe_output(result,self.profiles.get(model_id))
        gate=result.get('manifest',{}).get('final_check')
        if gate:
            self.log_event('执行反馈 · 格式 '+gate['format']['status']+' / 工程 '+gate['project']['status']+' / 模型试读 '+gate['native']['status']+'；具体依据和范围见结果页。')
        items=output_review.cards(result,check)
        summaries=output_review.selection_summaries(items,result.get('failed_tasks',[]),self.selected_recommendations,
                                                    result=result)
        self.result_cards.render(items,check,summaries=summaries)
        self.set_candidate_options(result)
        self.ui.text(self.export_button, '下载结果与检查记录')
        self.export_button.setEnabled(True)
        if result.get("mode") == "modflow6":
            self.result_cards.update_check(check, notice=result["local"]["reason"])
            self.report_milestone(result["local"]["reason"])
            return
        if self.wrf_nomination_running:
            self.wrf_nomination_running=False
            title, details = output_review.station_gap_nomination(result)
            self.ui.text(self.recommendation_status, title)
            self.ui.plain(self.wrf_nomination_view, details)
            self.ui.text(self.search_button, '查看评分与输出' if check.get('task_scope') == 'wrf_station_gap' else '重新开始小样本推荐')
            self.search_button.setEnabled(True)
        if check.get('task_scope') == 'wrf_station_gap':
            self.review_reply = None
            self.result_cards.update_check(check)
            self.record_step('输出检查', '已核对站点补缺结果与本地评分记录')
            self.report_milestone('请查看站点补缺的本地评分和输出。')
            return
        key=self.effective_api_key()
        mock=self.mock.isChecked()
        if not key and not mock:
            self.result_cards.update_check(check,notice='在首页连接 DeepSeek 后，可自动补充线上复核。')
            self.record_step('输出检查','本地检查已结束，线上复核未运行')
            self.report_milestone('本地处理已结束，请查看输出检查结论。')
            return

        request=output_review.review_request(check,items,summaries=summaries)
        self.result_cards.update_check(check,notice="正在复核脱敏的输出包清单…",
                                       pending=[row['id'] for row in request['selected_plans']])
        summary_file=Path(self.task.name)/"output-review-request.json"

        def review(log):
            summary_file.write_text(s.dump(request),encoding='utf8')
            return s.review_model_output(result,self.profiles.get(model_id),api_key=key,mock=mock,progress=log,
                                         summaries=summaries)

        def finish(value):
            reply,notice=value
            self.review_reply=reply
            from .issues import output,item
            rows=output(result,reply)
            if notice:rows.append(item('最终线上核对',None,notice))
            self.present_issues(rows)
            if reply and mock:
                notice="模拟复核 · 未调用线上 API"
            self.result_cards.update_check(check,reply,notice,simulated=mock)
            self.record_step('输出检查','可在结果页查看检查结论与未完成项')
            self.report_milestone('处理已结束，请查看输出检查结论。')

        self.work(review,finish)

    def set_candidate_options(self,result):
        from .result_summary import candidate_options
        rows = candidate_options(result) if result else []
        tasks = {row["task"] for row in rows}
        self.candidate_select.clear()
        for row in rows:
            score=row['metrics']
            selected=' · 默认交付' if row['selected'] else ' · 可试用' if row.get('trial') else ''
            phase={"mutation": "变异候选", "recommended_graph": "推荐起点",
                   "station": "站点留出复核"}.get(row["phase"], "已评价对照")
            task = f"{row['task']} · " if len(tasks) > 1 else ""
            title = f"{task}第 {row['rank']} 名 · {row['title']} · {row['source_type']} · RMSE {score['RMSE']:.4g}"
            self.candidate_select.addItem(title + selected, row)
            self.candidate_select.setItemData(self.candidate_select.count() - 1, f"{phase} · {title}{selected}",
                                              Qt.ItemDataRole.ToolTipRole)
        self.ui.combo(self.candidate_select)
        if rows:
            self.candidate_select.setCurrentIndex(next((i for i, row in enumerate(rows) if row["selected"]), 0))
        available=self.candidate_select.count()>0
        self.candidate_select.setEnabled(available)
        self.candidate_export.setEnabled(available)
        for widget in (self.candidate_label,self.candidate_select,self.candidate_export,self.candidate_note):widget.setVisible(available)
        if not available:
            self.candidate_note.clear()
        else:self.candidate_changed()

    def candidate_changed(self,*_):
        row=self.candidate_select.currentData()
        if not row:return
        reference=('格点代理，不能代表独立实测精度' if row['reference_basis'] in {'PRIMARY_GRID_RECONSTRUCTION_PROXY','REDUCED_SCALE_PRODUCT_RECONSTRUCTION','COARSE_PRODUCT_RECONSTRUCTION_ONLY'}
                   else '按已声明的验证参考；独立性以验收记录为准')
        if row["phase"] == "modflow6":
            reference = f"{row['field']} · {row['unit']} · " + reference + "。另存工程不改变默认交付"
        parameters=json.dumps(row['parameters'],ensure_ascii=False)
        self.candidate_select.setToolTip(self.candidate_select.currentText())
        self.ui.text(self.candidate_note, f"{row['title']} · {row['source_type']} · MAE {row['metrics']['MAE']:.4g} · "
            f"样本 {row['metrics']['count']}\n{reference}。" + (f" 参数 {parameters}。" if row["parameters"] else ""))

    def export_candidate_now(self):
        from .result_summary import export_evaluated_candidate, export_station_candidate
        row=self.candidate_select.currentData()
        if not row or not self.result:raise ValueError('请先完成搜索并选择已评价的候选')
        assert_current(self.scan)
        project = row["phase"] == "modflow6"
        filename = "MODFLOW6-selected-project.zip" if project else "EcoData-selected-product.zip"
        path=QFileDialog.getSaveFileName(self,self.ui.tr('导出所选方案的数据产品'),filename,'ZIP (*.zip)')[0]
        if not path:return
        if not path.lower().endswith('.zip'):path+='.zip'
        destination=self.download_destination(path)
        protected={p.resolve() for p,*_ in self.scan['signature']}
        if self.result.get('original_archive'):protected.add(Path(self.result['original_archive']).resolve())
        if destination in protected:raise ValueError('不能覆盖原始输入或默认工程包')
        def finished(path):
            import zipfile
            with zipfile.ZipFile(path) as archive:receipt=json.loads(archive.read('selection.json'))
            same=receipt['default_product_comparison']['same_values']
            notice='本输入上的产品数值与默认方案相同。' if same else '所选产品与默认方案存在数值差异，不代表精度更高。'
            current=self.candidate_select.currentData()
            if current == row:
                self.ui.text(self.candidate_note, self.ui.source(self.candidate_note, 'text', self.candidate_note.text())+'\n'+notice)
            self.ui.status(self.statusBar(), f'已导出 {row["title"]} · {path.name}')
        scan, result = self.scan, self.result
        def perform(log):
            if project:
                from .modflow6_choices import export
                return export(scan, result, row["key"], destination, log)
            if row.get("product"):
                return export_station_candidate(row, destination)
            return export_evaluated_candidate(row['search_folder'], row['key'], destination)

        self.work(perform, finished)

    def export_now(self):
        self.check_config()
        if not self.result: raise ValueError("请先完成本地检查")
        assert_current(self.scan)
        path=QFileDialog.getSaveFileName(self,self.ui.tr("下载处理结果"),self.ui.tr("模拟技术引擎-结果.zip"),"ZIP (*.zip)")[0]
        if not path: return
        if not path.lower().endswith(".zip"): path+=".zip"
        dst=self.download_destination(path)
        if any(p==dst for p,*_ in self.scan["signature"]): raise ValueError("不能覆盖原始输入")
        if "original_archive" in self.result:
            result,reply=self.result,self.review_reply
            self.work(lambda _:s.export_original_zip(result,dst,reply),
                      lambda path:self.finish_download(dst))
            return
        planning,review,result=self.plan_reply,self.review_reply,self.result
        self.work(lambda _:s.export_bundle(result,dst,planning,review),lambda n:self.finish_download(dst))

    def finish_download(self,destination):
        """Products stay until save succeeds; then release this task's working data."""
        import gc
        destination=Path(destination).resolve(strict=True)
        task=Path(self.task.name).resolve()
        if destination.is_relative_to(task):
            self.ui.status(self.statusBar(), '结果保存在工作目录内，已保留副本；请另存到个人目录后再清理。')
            return
        self.result=self.prepared=self.approved=self.plan_reply=self.review_reply=None
        self.scan=self.scanner.cached=None
        self.modflow_prepared=None
        self.modflow_solve=None
        self.selected={};self.candidates={}
        self.table.setRowCount(0)
        self.batch_timer.stop()
        self.decision_batches=[]
        self.set_batch_view(self.decision_batch_index,[])
        self.set_batch_view(self.recommend_batch_index,[])
        self.clear_batch_replies()
        self.gated={}
        self.selected_recommendations=[]
        self.recommendation_rows=[]
        self.clear_recommendation_cards()
        self.search_button.setEnabled(False)
        self.set_candidate_options(None)
        self.export_button.setEnabled(False)
        self.ui.text(self.export_button, '结果已保存')
        gc.collect()
        failures=[]
        for directory in (self.run_temp,self.task):
            if directory is not None:
                try:directory.cleanup()
                except (OSError,ValueError) as exc:failures.append(str(exc))
        self.run_temp=None
        self.task=TemporaryDirectory(prefix='ecodata-desktop-')
        self.last_cleanup=dict(status='PARTIAL' if failures else 'COMPLETED',failures=failures,
                               saved_result=str(destination),working_directory=str(task))
        self.log_event('工作副本清理：'+('部分文件仍占用，下次启动重试；'+'；'.join(failures) if failures else '已完成；原始输入和已保存结果保留。'))
        self.ui.status(self.statusBar(), '结果已保存：'+str(destination)+('；部分临时文件待下次启动清理' if failures else '；工作副本已清理'))

    def closeEvent(self,event):
        if self.thread is not None:
            event.ignore()
            self.ui.status(self.statusBar(), "当前操作完成后可关闭窗口")
        else:
            for directory in (self.run_temp,self.task):
                if directory is not None:
                    try:directory.cleanup()
                    except (OSError,ValueError) as exc:
                        self.log_event('临时文件仍被占用，将在下次启动时重试清理：'+str(exc))
            event.accept()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("path",nargs="?")
    args=parser.parse_args()
    app=QApplication(sys.argv[:1])
    from PySide6.QtCore import QSettings
    window=Window(settings=QSettings("EcoDataEngine", "Desktop"))
    window.show()
    if args.path:
        window.path.setText(args.path)

    return app.exec()

if __name__=="__main__":
    raise SystemExit(main())
