
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


# ============================================================
# SMART STOCK ALERT - DATA PIPELINE V2
#
# - Dashboard dieu khien cap nhat thu cong.
# - Khong tu dong chay khi import module.
# - Theo doi worker va trang thai thuc te.
# - Thu thap SSI va chay cac script phan tich hien co.
# - Cong bo snapshot atomic.
# - Giu snapshot cu neu pipeline that bai.
# ============================================================


# ============================================================
# 1. CAU HINH DU AN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data_processed"
CSV_DIR = DATA_DIR / "csv"
LOG_DIR = DATA_DIR / "pipeline_logs"
PUBLISHED_DIR = DATA_DIR / "published"

STATUS_FILE = DATA_DIR / "pipeline_status.json"
LOCK_FILE = DATA_DIR / "pipeline.lock"
ACTIVE_DATASET_FILE = PUBLISHED_DIR / "active_dataset.json"

COLLECTOR_SCRIPT = PROJECT_DIR / "data" / "market_data.py"

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


# ============================================================
# 2. CAC SCRIPT PHAN TICH HIEN CO
# ============================================================

ANALYSIS_STEPS = [
    {
        "name": "Doi chieu gia",
        "script": PROJECT_DIR / "step2_reconcile.py",
        "outputs": [
            "price_reconciliation.csv",
        ],
    },
    {
        "name": "Chuan hoa du lieu",
        "script": PROJECT_DIR / "analytics" / "prepare_daily_data.py",
        "outputs": [
            "daily_stock_data.csv",
            "daily_data_quality_report.csv",
        ],
    },
    {
        "name": "Phat hien bat thuong",
        "script": PROJECT_DIR / "analytics" / "daily_anomaly_detector.py",
        "outputs": [
            "daily_anomaly_results.csv",
            "daily_market_anomaly_summary.csv",
        ],
    },
    {
        "name": "Backtest T+1",
        "script": PROJECT_DIR / "analytics" / "backtest_alerts.py",
        "outputs": [
            "backtest_alert_episodes.csv",
            "backtest_board_performance.csv",
            "backtest_market_wide_days.csv",
            "backtest_thresholds.csv",
            "backtest_control_group.csv",
            "backtest_baseline_performance.csv",
            "backtest_signal_performance.csv",
            "backtest_missing_t1.csv",
            "backtest_bootstrap_ci.csv",
            "backtest_data_quality.csv",
        ],
    },
]


# ============================================================
# 3. FILE DU LIEU
# ============================================================

RAW_FILES = [
    "securities.csv",
    "summary.csv",
    "ohlcv.csv",
]

COLLECTOR_FILES = {
    "securities.csv",
    "summary.csv",
    "ohlcv.csv",
    "collection_status.csv",
    "collection_errors.csv",
}

PUBLISHED_FILES = sorted(set(
    ["securities.csv"]
    + [
        filename
        for step in ANALYSIS_STEPS
        for filename in step["outputs"]
    ]
))

TOTAL_PIPELINE_STEPS = len(ANALYSIS_STEPS) + 2


# ============================================================
# 4. THOI GIAN VA THU MUC
# ============================================================

def now_text():
    return datetime.now(VN_TZ).isoformat(timespec="seconds")


def today_text():
    return datetime.now(VN_TZ).date().isoformat()


def ensure_directories():
    for folder in [
        DATA_DIR,
        CSV_DIR,
        LOG_DIR,
        PUBLISHED_DIR,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# 5. JSON ATOMIC
# ============================================================

def save_json_atomic(path, data):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + "_",
        suffix=".tmp",
        dir=str(path.parent),
    )

    temporary = Path(temporary_name)

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary,
            path,
        )

    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path, default=None):
    path = Path(path)

    if not path.exists():
        return default

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        return default


# ============================================================
# 6. KIEM TRA TIEN TRINH
# ============================================================

def process_is_alive(pid):
    if pid is None:
        return False

    try:
        pid = int(pid)

        if pid <= 0:
            return False

        if os.name == "nt":
            result = subprocess.run(
                [
                    "tasklist",
                    "/FI",
                    f"PID eq {pid}",
                    "/FO",
                    "CSV",
                    "/NH",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )

            if result.returncode != 0:
                return False

            return f'"{pid}"' in result.stdout

        os.kill(pid, 0)
        return True

    except (
        OSError,
        ValueError,
        TypeError,
        subprocess.SubprocessError,
    ):
        return False


def get_lock_info():
    data = read_json(
        LOCK_FILE,
        {},
    )

    return data if isinstance(data, dict) else {}


def is_pipeline_running():
    if not LOCK_FILE.exists():
        return False

    lock_info = get_lock_info()
    pid = lock_info.get("pid")

    if process_is_alive(pid):
        return True

    return False


def acquire_lock():
    ensure_directories()

    # Neu lock cu ton tai va worker con song,
    # khong cho chay pipeline moi.
    if LOCK_FILE.exists():

        lock_info = get_lock_info()
        old_pid = lock_info.get("pid")

        if process_is_alive(old_pid):
            return False

        # Lock khong con worker so huu.
        # Chi xoa khi xac nhan PID da dung.
        try:
            LOCK_FILE.unlink(missing_ok=True)
        except OSError:
            return False

    try:
        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    "pid": os.getpid(),
                    "started_at": now_text(),
                },
                file,
                ensure_ascii=False,
            )

        return True

    except FileExistsError:
        return False


def update_lock_pid(pid):
    save_json_atomic(
        LOCK_FILE,
        {
            "pid": int(pid),
            "started_at": now_text(),
        },
    )


def release_lock():
    try:
        if not LOCK_FILE.exists():
            return

        lock_info = get_lock_info()
        lock_pid = lock_info.get("pid")

        # Chi xoa lock neu tien trinh hien tai la chu so huu.
        if lock_pid is not None:
            if int(lock_pid) != os.getpid():
                return

        LOCK_FILE.unlink(missing_ok=True)

    except (OSError, ValueError, TypeError):
        pass


# ============================================================
# 7. TRANG THAI PIPELINE
# ============================================================

def get_pipeline_status():
    status = read_json(
        STATUS_FILE,
        {},
    )

    if not isinstance(status, dict):
        status = {}

    if not status:
        return {
            "status": "not_run",
            "message": "Chua co lan cap nhat nao.",
            "current_step": None,
            "completed_steps": [],
            "total_steps": TOTAL_PIPELINE_STEPS,
            "progress": 0,
            "last_run": None,
            "log_file": None,
            "error": None,
        }

    # Tu phat hien trang thai cu bi bo lai.
    if status.get("status") in {
        "running",
        "queued",
    }:

        lock_info = get_lock_info()
        lock_pid = lock_info.get("pid")

        if not process_is_alive(lock_pid):

            status.update({
                "status": "interrupted",
                "message": (
                    "Pipeline da bi gian doan hoac "
                    "worker da ket thuc bat thuong. "
                    "Snapshot cu van duoc giu."
                ),
                "current_step": None,
                "progress": 0,
                "error": (
                    "Khong tim thay worker dang so huu lock."
                ),
                "interrupted_at": now_text(),
                "updated_at": now_text(),
            })

            save_json_atomic(
                STATUS_FILE,
                status,
            )

    return status


def update_status(**kwargs):
    status = get_pipeline_status()

    status.update(kwargs)
    status["updated_at"] = now_text()

    save_json_atomic(
        STATUS_FILE,
        status,
    )

    return status


# ============================================================
# 8. LOG
# ============================================================

def create_log_file():
    ensure_directories()

    filename = (
        "pipeline_"
        + datetime.now(VN_TZ).strftime("%Y%m%d_%H%M%S_%f")
        + ".log"
    )

    return LOG_DIR / filename


def write_log(log_file, message):
    line = f"[{now_text()}] {message}"

    print(
        line,
        flush=True,
    )

    with open(
        log_file,
        "a",
        encoding="utf-8",
    ) as file:
        file.write(line + "\n")
        file.flush()


def get_pipeline_log(max_lines=100):
    status = get_pipeline_status()

    log_path = status.get("log_file")

    if not log_path:
        return []

    path = Path(log_path)

    if not path.is_absolute():
        path = PROJECT_DIR / path

    if not path.exists():
        return []

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file:
            return file.readlines()[-max_lines:]

    except OSError:
        return []


# ============================================================
# 9. HASH DU LIEU GOC
# ============================================================

def file_hash(path):
    path = Path(path)

    if not path.exists():
        return None

    digest = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_raw_hashes():
    return {
        filename: file_hash(CSV_DIR / filename)
        for filename in RAW_FILES
    }


def get_changed_files(before, after):
    return [
        filename
        for filename in RAW_FILES
        if before.get(filename) != after.get(filename)
    ]


# ============================================================
# 10. BACKUP FILE PHAN TICH
# ============================================================

def backup_analysis_files():
    backup_dir = Path(
        tempfile.mkdtemp(
            prefix="pipeline_backup_",
            dir=DATA_DIR,
        )
    )

    try:
        for source in CSV_DIR.glob("*.csv"):

            if source.name in COLLECTOR_FILES:
                continue

            shutil.copy2(
                source,
                backup_dir / source.name,
            )

        return backup_dir

    except Exception:
        shutil.rmtree(
            backup_dir,
            ignore_errors=True,
        )
        raise


def restore_analysis_files(backup_dir):
    if not backup_dir or not backup_dir.exists():
        return

    try:
        for backup_file in backup_dir.glob("*.csv"):
            shutil.copy2(
                backup_file,
                CSV_DIR / backup_file.name,
            )

    finally:
        shutil.rmtree(
            backup_dir,
            ignore_errors=True,
        )


# ============================================================
# 11. KIEM TRA LOI COLLECTOR
# ============================================================

def count_csv_rows(path):
    path = Path(path)

    if not path.exists():
        return 0

    try:
        with open(
            path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            return max(
                sum(1 for _ in csv.reader(file)) - 1,
                0,
            )

    except (OSError, csv.Error):
        return 0


# ============================================================
# 12. CHAY SCRIPT CON
# ============================================================

def run_script(
    script_path,
    step_name,
    log_file,
    progress,
):
    script_path = Path(script_path)

    if not script_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay script: {script_path}"
        )

    update_status(
        status="running",
        current_step=step_name,
        progress=progress,
        message=f"Dang thuc hien: {step_name}",
    )

    write_log(
        log_file,
        f"BAT DAU: {step_name}",
    )

    command = [
        sys.executable,
        str(script_path),
    ]

    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"

    with open(
        log_file,
        "a",
        encoding="utf-8",
    ) as log:

        log.write(
            f"\n===== {step_name} =====\n"
        )

        log.write(
            "COMMAND: "
            + " ".join(command)
            + "\n\n"
        )

        log.flush()

        result = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            text=True,
            check=False,
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} that bai. "
            f"Exit code={result.returncode}"
        )

    write_log(
        log_file,
        f"HOAN TAT: {step_name}",
    )


# ============================================================
# 13. THU THAP SSI
# ============================================================

def run_collector(log_file):
    if not COLLECTOR_SCRIPT.exists():
        raise FileNotFoundError(
            f"Khong tim thay collector: {COLLECTOR_SCRIPT}"
        )

    errors_file = CSV_DIR / "collection_errors.csv"

    errors_before = count_csv_rows(
        errors_file
    )

    update_status(
        status="running",
        current_step="Thu thap du lieu SSI",
        progress=5,
        message="Dang thu thap du lieu tu SSI.",
    )

    write_log(
        log_file,
        "BAT DAU THU THAP DU LIEU SSI.",
    )

    backup_dir = backup_analysis_files()

    try:
        run_script(
            COLLECTOR_SCRIPT,
            "Thu thap du lieu SSI",
            log_file,
            5,
        )

    finally:
        restore_analysis_files(
            backup_dir
        )

    errors_after = count_csv_rows(
        errors_file
    )

    new_errors = max(
        errors_after - errors_before,
        0,
    )

    write_log(
        log_file,
        f"So loi thu thap moi: {new_errors}",
    )

    if new_errors > 0:
        raise RuntimeError(
            f"Collector ghi nhan {new_errors} loi moi. "
            "Khong cong bo snapshot."
        )


# ============================================================
# 14. KIEM TRA OUTPUT TUNG BUOC
# ============================================================

def validate_step_outputs(step):
    missing = []

    for filename in step["outputs"]:
        path = CSV_DIR / filename

        if not path.exists():
            missing.append(
                filename + " (khong ton tai)"
            )

        elif path.stat().st_size == 0:
            missing.append(
                filename + " (file rong)"
            )

    if missing:
        raise FileNotFoundError(
            "Thieu dau ra: " + ", ".join(missing)
        )


# ============================================================
# 15. CHAY CAC BUOC PHAN TICH
# ============================================================

def run_analysis(log_file):
    completed = []
    total = len(ANALYSIS_STEPS)

    for index, step in enumerate(
        ANALYSIS_STEPS,
        start=1,
    ):

        progress = 10 + int(
            index / total * 75
        )

        run_script(
            step["script"],
            step["name"],
            log_file,
            progress,
        )

        validate_step_outputs(step)

        completed.append(
            step["name"]
        )

        update_status(
            completed_steps=completed,
            progress=progress,
        )

    return completed


# ============================================================
# 16. KIEM TRA FILE CONG BO
# ============================================================

def validate_outputs():
    problems = []

    for filename in PUBLISHED_FILES:

        path = CSV_DIR / filename

        if not path.exists():
            problems.append(
                filename + " (khong ton tai)"
            )
            continue

        if path.stat().st_size == 0:
            problems.append(
                filename + " (file rong)"
            )
            continue

        try:
            with open(
                path,
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                reader = csv.reader(file)
                header = next(reader, None)

                if not header:
                    problems.append(
                        filename + " (khong co header)"
                    )

        except (
            OSError,
            csv.Error,
            UnicodeError,
        ):
            problems.append(
                filename + " (khong doc duoc)"
            )

    if problems:
        raise RuntimeError(
            "Kiem tra dau ra that bai: "
            + "; ".join(problems)
        )


# ============================================================
# 17. SNAPSHOT
# ============================================================

def get_active_manifest():
    manifest = read_json(
        ACTIVE_DATASET_FILE,
        None,
    )

    if not isinstance(manifest, dict):
        return None

    return manifest


def get_active_snapshot():
    manifest = get_active_manifest()

    if not manifest:
        return None

    snapshot_name = manifest.get("snapshot")

    if not snapshot_name:
        return None

    snapshot_dir = PUBLISHED_DIR / snapshot_name

    if not snapshot_dir.is_dir():
        return None

    return snapshot_dir


def publish_snapshot(log_file=None):
    validate_outputs()

    snapshot_name = (
        "snapshot_"
        + datetime.now(VN_TZ).strftime("%Y%m%d_%H%M%S_%f")
    )

    snapshot_dir = PUBLISHED_DIR / snapshot_name

    snapshot_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    try:
        for filename in PUBLISHED_FILES:

            source = CSV_DIR / filename
            destination = snapshot_dir / filename

            if not source.exists():
                raise FileNotFoundError(
                    f"Khong tim thay: {filename}"
                )

            shutil.copy2(
                source,
                destination,
            )

        manifest = {
            "snapshot": snapshot_name,
            "published_at": now_text(),
            "files": PUBLISHED_FILES,
        }

        save_json_atomic(
            snapshot_dir / "manifest.json",
            manifest,
        )

        # Chi chuyen active sau khi snapshot da copy xong.
        save_json_atomic(
            ACTIVE_DATASET_FILE,
            manifest,
        )

        if log_file:
            write_log(
                log_file,
                f"DA CONG BO SNAPSHOT: {snapshot_name}",
            )

        return manifest

    except Exception:
        shutil.rmtree(
            snapshot_dir,
            ignore_errors=True,
        )
        raise


# ============================================================
# 18. DIEU PHOI PIPELINE
# ============================================================

def execute_pipeline(force_rebuild=False):
    ensure_directories()

    log_file = create_log_file()
    started_at = now_text()

    before_hashes = {}
    changed_files = []
    completed_steps = []

    update_status(
        status="running",
        message="Pipeline dang khoi dong.",
        current_step="Khoi tao",
        progress=1,
        started_at=started_at,
        last_run=started_at,
        last_attempt_date=today_text(),
        log_file=str(log_file),
        error=None,
        completed_steps=[],
        total_steps=TOTAL_PIPELINE_STEPS,
        force_rebuild=force_rebuild,
    )

    try:
        write_log(
            log_file,
            "SMART STOCK ALERT - PIPELINE V2",
        )

        write_log(
            log_file,
            "BAT DAU QUY TRINH CAP NHAT.",
        )

        # ----------------------------------------------------
        # STEP 1: HASH DU LIEU TRUOC THU THAP
        # ----------------------------------------------------

        before_hashes = get_raw_hashes()

        # ----------------------------------------------------
        # STEP 2: THU THAP SSI
        # ----------------------------------------------------

        run_collector(log_file)

        # ----------------------------------------------------
        # STEP 3: SO SANH HASH
        # ----------------------------------------------------

        after_hashes = get_raw_hashes()

        changed_files = get_changed_files(
            before_hashes,
            after_hashes,
        )

        data_changed = bool(changed_files)

        write_log(
            log_file,
            "Du lieu goc thay doi: "
            + (
                ", ".join(changed_files)
                if changed_files
                else "KHONG"
            ),
        )

        rebuild_required = bool(
            data_changed or force_rebuild
        )

        # ----------------------------------------------------
        # STEP 4: PHAN TICH
        # ----------------------------------------------------

        if rebuild_required:

            update_status(
                current_step="Xu ly va phan tich du lieu",
                progress=10,
                message="Dang chay cac buoc phan tich.",
                data_changed=data_changed,
                changed_raw_files=changed_files,
            )

            completed_steps = run_analysis(
                log_file
            )

            validate_outputs()

            # ------------------------------------------------
            # STEP 5: CONG BO SNAPSHOT
            # ------------------------------------------------

            update_status(
                current_step="Cong bo snapshot",
                progress=92,
                message="Dang cong bo snapshot moi.",
            )

            manifest = publish_snapshot(
                log_file
            )

            final_status = "completed"

            message = (
                "Cap nhat va cong bo snapshot thanh cong."
            )

        else:

            # Khong co du lieu moi:
            # Khong chay lai cac script phan tich.
            validate_outputs()

            manifest = get_active_manifest()

            if get_active_snapshot() is None:

                manifest = publish_snapshot(
                    log_file
                )

                final_status = "completed"

                message = (
                    "Da tao snapshot dau tien tu du lieu hien co."
                )

            else:

                final_status = "no_data_change"

                message = (
                    "Khong co du lieu goc moi. "
                    "Tiep tuc su dung snapshot hien tai."
                )

        # ----------------------------------------------------
        # STEP 6: KET THUC
        # ----------------------------------------------------

        finished_at = now_text()

        result = {
            "status": final_status,
            "message": message,
            "current_step": None,
            "progress": 100,
            "completed_steps": completed_steps,
            "total_steps": TOTAL_PIPELINE_STEPS,
            "data_changed": data_changed,
            "force_rebuild": force_rebuild,
            "changed_raw_files": changed_files,
            "started_at": started_at,
            "finished_at": finished_at,
            "last_run": finished_at,
            "last_attempt_date": today_text(),
            "snapshot": (
                manifest.get("snapshot")
                if manifest
                else None
            ),
            "snapshot_published_at": (
                manifest.get("published_at")
                if manifest
                else None
            ),
            "log_file": str(log_file),
            "error": None,
        }

        update_status(
            **result
        )

        write_log(
            log_file,
            "PIPELINE KET THUC: " + final_status,
        )

        return result

    except Exception as error:

        error_text = (
            f"{type(error).__name__}: {error}"
        )

        write_log(
            log_file,
            "PIPELINE THAT BAI: " + error_text,
        )

        result = {
            "status": "failed",
            "message": (
                "Cap nhat that bai. "
                "Snapshot cu duoc giu nguyen."
            ),
            "current_step": None,
            "progress": 0,
            "completed_steps": completed_steps,
            "total_steps": TOTAL_PIPELINE_STEPS,
            "changed_raw_files": changed_files,
            "started_at": started_at,
            "finished_at": now_text(),
            "last_run": started_at,
            "last_attempt_date": today_text(),
            "log_file": str(log_file),
            "error": error_text,
        }

        update_status(
            **result
        )

        return result


# ============================================================
# 19. KHOI CHAY WORKER TU DASHBOARD
# ============================================================

def start_pipeline(force_rebuild=False):
    """
    Duoc goi khi nguoi dung nhan nut cap nhat.
    Khong chay khi import module.
    """

    ensure_directories()

    # Phat hien worker dang chay.
    if is_pipeline_running():

        return {
            "status": "running",
            "started": False,
            "message": (
                "Pipeline dang chay. "
                "Vui long doi hoan tat."
            ),
        }

    if not acquire_lock():

        return {
            "status": "running",
            "started": False,
            "message": (
                "Khong the tao khoa pipeline."
            ),
        }

    worker_log = LOG_DIR / "pipeline_worker.log"

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
    ]

    if force_rebuild:
        command.append(
            "--force-rebuild"
        )

    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"

    try:
        with open(
            worker_log,
            "a",
            encoding="utf-8",
        ) as output:

            output.write(
                f"\n[{now_text()}] START PIPELINE WORKER\n"
            )

            output.flush()

            options = {
                "cwd": str(PROJECT_DIR),
                "stdout": output,
                "stderr": subprocess.STDOUT,
                "env": environment,
                "close_fds": True,
            }

            if os.name == "nt":

                options["creationflags"] = (
                    subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NEW_PROCESS_GROUP
                )

            else:

                options["start_new_session"] = True

            process = subprocess.Popen(
                command,
                **options,
            )

        # Gan PID worker vao lock.
        update_lock_pid(
            process.pid
        )

        update_status(
            status="queued",
            message="Da gui yeu cau cap nhat. Worker dang khoi dong.",
            current_step="Dang khoi dong",
            progress=0,
            started_at=now_text(),
            last_run=now_text(),
            last_attempt_date=today_text(),
            log_file=str(worker_log),
            error=None,
            completed_steps=[],
            total_steps=TOTAL_PIPELINE_STEPS,
            force_rebuild=force_rebuild,
        )

        return {
            "status": "queued",
            "started": True,
            "worker_pid": process.pid,
            "message": "Da khoi dong pipeline nen.",
        }

    except Exception as error:

        release_lock()

        update_status(
            status="failed",
            message="Khong khoi dong duoc worker.",
            error=str(error),
            current_step=None,
            progress=0,
        )

        return {
            "status": "failed",
            "started": False,
            "message": str(error),
        }


# ============================================================
# 20. WORKER ENTRY POINT
# ============================================================

def run_worker(force_rebuild=False):
    try:
        # Worker tro thanh chu so huu lock.
        update_lock_pid(
            os.getpid()
        )

        execute_pipeline(
            force_rebuild=force_rebuild
        )

    except Exception as error:

        update_status(
            status="failed",
            message="Worker gap loi khong xu ly duoc.",
            error=str(error),
            current_step=None,
            progress=0,
        )

    finally:
        release_lock()


# ============================================================
# 21. CHAY TRUC TIEP BANG POWERSHELL
# ============================================================

if __name__ == "__main__":

    if "--worker" in sys.argv:

        run_worker(
            force_rebuild=(
                "--force-rebuild" in sys.argv
            )
        )

    else:

        if not acquire_lock():

            print(
                "Pipeline dang chay. Khong khoi dong them."
            )

        else:

            try:
                result = execute_pipeline(
                    force_rebuild=(
                        "--force-rebuild" in sys.argv
                    )
                )

                print(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        indent=4,
                    )
                )

            finally:
                release_lock()
