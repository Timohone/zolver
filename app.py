from __future__ import annotations

import atexit
import logging
import os
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from Puzzle.Puzzle import Puzzle

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Config:
    UPLOAD_FOLDER = Path('uploads')
    RESULTS_FOLDER = Path('results')
    SAMPLES_FOLDER = Path('resources/samples')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    HOST = '0.0.0.0'
    PORT = 8080
    DEBUG = True

Config.UPLOAD_FOLDER.mkdir(exist_ok=True)
Config.RESULTS_FOLDER.mkdir(exist_ok=True)


class SessionStatus(Enum):
    PENDING = 'pending'
    PROCESSING = 'processing'
    COMPLETED = 'completed'
    ERROR = 'error'


@dataclass
class PuzzleSession:
    session_id: str
    image_path: Path
    green_screen: bool = False
    status: SessionStatus = SessionStatus.PENDING
    progress: int = 0
    logs: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    error: Optional[str] = None
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    result_path: Optional[Path] = None
    temp_dir: Optional[tempfile.TemporaryDirectory] = None
    puzzle_data: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            'session_id': self.session_id,
            'status': self.status.value,
            'progress': self.progress,
            'logs': self.logs[-50:],
            'images': self.images,
            'error': self.error,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'result_path': str(self.result_path) if self.result_path else None
        }

    def add_log(self, message: str) -> None:
        self.logs.append(message)
        logger.info(f"[{self.session_id}] {message}")

    def cleanup(self) -> None:
        if self.temp_dir:
            try:
                self.temp_dir.cleanup()
            except Exception as e:
                logger.error(f"Error cleaning up temp directory: {e}")


class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, PuzzleSession] = {}
        self._lock = threading.Lock()

    def create_session(self, image_path: Path, green_screen: bool = False) -> PuzzleSession:
        session_id = str(uuid.uuid4())
        session = PuzzleSession(
            session_id=session_id,
            image_path=image_path,
            green_screen=green_screen
        )
        
        with self._lock:
            self._sessions[session_id] = session
        
        logger.info(f"Created session {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[PuzzleSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def get_all_sessions(self) -> List[PuzzleSession]:
        with self._lock:
            return list(self._sessions.values())

    def cleanup_all(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.cleanup()
            self._sessions.clear()


class PuzzleSolver:
    @staticmethod
    def solve_async(session: PuzzleSession) -> None:
        try:
            session.status = SessionStatus.PROCESSING
            session.progress = 10
            session.add_log("🔧 Initializing puzzle solver...")
            
            session.temp_dir = tempfile.TemporaryDirectory()
            os.environ["ZOLVER_TEMP_DIR"] = session.temp_dir.name
            
            session.add_log("🔍 Analyzing image and detecting puzzle pieces...")
            session.progress = 15
            
            try:
                puzzle = Puzzle(
                    str(session.image_path),
                    viewer=None,
                    green_screen=session.green_screen
                )
            except IndexError:
                raise ValueError(
                    "Unable to detect puzzle pieces in the image. "
                    "Please ensure your image contains a clear puzzle with multiple pieces. "
                    "Try using a different image or enable 'green background removal' for real puzzle photos."
                )
            
            original_log = puzzle.log
            def custom_log(*args):
                message = " ".join(map(str, args))
                session.add_log(message)
                original_log(*args)
            puzzle.log = custom_log
            
            session.progress = 30
            session.add_log("🧩 Solving puzzle...")
            
            puzzle.solve_puzzle()
            
            session.progress = 85
            session.add_log("📊 Extracting puzzle solution data...")
            
            session.puzzle_data = PuzzleSolver._extract_puzzle_data(puzzle)
            
            session.progress = 90
            session.add_log("📦 Collecting result images...")
            
            image_count = PuzzleSolver._collect_results(session)
            
            if image_count == 0:
                raise ValueError(
                    "Puzzle solving completed but no result images were generated. "
                    "This may indicate an issue with the image export."
                )
            
            session.progress = 100
            session.status = SessionStatus.COMPLETED
            session.end_time = datetime.now()
            
            duration = (session.end_time - session.start_time).total_seconds()
            session.add_log(f"✅ Puzzle solved successfully in {duration:.2f} seconds")
            session.add_log(f"📊 Generated {image_count} result images")
            
        except ValueError as e:
            PuzzleSolver._handle_error(session, str(e), is_user_error=True)
        except Exception as e:
            error_msg = PuzzleSolver._parse_error(e)
            PuzzleSolver._handle_error(session, error_msg, is_user_error=False)
            import traceback
            traceback.print_exc()

    @staticmethod
    def _extract_puzzle_data(puzzle: Puzzle) -> Dict:
        pieces_data = []
        
        for piece_id, piece in enumerate(puzzle.pieces_):
            coord = piece.coord if hasattr(piece, 'coord') else (0, 0)
            bbox = piece.get_bbox()
            
            edge_data = {}
            for direction in ['N', 'S', 'E', 'W']:
                edge = piece.edge_in_direction(direction)
                if edge:
                    edge_data[direction] = {
                        'type': str(edge.type_edge),
                        'is_border': edge.type_edge.name == 'BORDER'
                    }
            
            pieces_data.append({
                'id': piece_id,
                'position': {'x': coord[0], 'y': coord[1]},
                'bbox': {
                    'x_min': int(bbox[0]),
                    'y_min': int(bbox[1]),
                    'x_max': int(bbox[2]),
                    'y_max': int(bbox[3])
                },
                'is_border': piece.is_border,
                'edges': edge_data
            })
        
        puzzle_bbox = puzzle.get_bbox()
        
        return {
            'pieces': pieces_data,
            'dimensions': {
                'x_min': int(puzzle_bbox[0]),
                'y_min': int(puzzle_bbox[1]),
                'x_max': int(puzzle_bbox[2]),
                'y_max': int(puzzle_bbox[3]),
                'width': int(puzzle_bbox[2] - puzzle_bbox[0]),
                'height': int(puzzle_bbox[3] - puzzle_bbox[1])
            },
            'total_pieces': len(pieces_data)
        }

    @staticmethod
    def _collect_results(session: PuzzleSession) -> int:
        result_dir = Config.RESULTS_FOLDER / session.session_id
        result_dir.mkdir(parents=True, exist_ok=True)
        
        temp_path = Path(session.temp_dir.name)
        temp_files = list(temp_path.glob('*'))
        session.add_log(f"Found {len(temp_files)} files in temp directory")
        
        image_count = 0
        
        for i in range(1, 1000):
            colored_path = temp_path / f"colored{i:03d}.png"
            if colored_path.exists():
                final_path = result_dir / f"step_{i:03d}.png"
                shutil.copy(colored_path, final_path)
                session.images.append(f"/results/{session.session_id}/step_{i:03d}.png")
                image_count += 1
            else:
                break
        
        result_colored = temp_path / "colored.png"
        if result_colored.exists():
            final_result = result_dir / "result.png"
            shutil.copy(result_colored, final_result)
            session.result_path = final_result
            session.images.append(f"/results/{session.session_id}/result.png")
            image_count += 1
        
        return image_count

    @staticmethod
    def _parse_error(error: Exception) -> str:
        error_msg = str(error)
        error_type = type(error).__name__
        
        if "list index out of range" in error_msg or error_type == "IndexError":
            return (
                "Failed to detect puzzle pieces. "
                "The image may not contain a valid puzzle, or the pieces are not clearly visible. "
                "Tips: Use a high-contrast image, ensure pieces are separated, or try the green screen option for photos."
            )
        elif "cannot identify image file" in error_msg.lower():
            return "Invalid or corrupted image file. Please upload a valid image (PNG, JPG, etc.)."
        
        return f"An unexpected error occurred: {error_msg}"

    @staticmethod
    def _handle_error(session: PuzzleSession, error_msg: str, is_user_error: bool) -> None:
        session.status = SessionStatus.ERROR
        session.error = error_msg
        session.end_time = datetime.now()
        session.add_log(f"❌ Error: {error_msg}")
        
        if is_user_error:
            logger.warning(f"User error in session {session.session_id}: {error_msg}")
        else:
            logger.error(f"System error in session {session.session_id}: {error_msg}")


app = Flask(
    __name__,
    static_folder='web/static',
    template_folder='web/templates'
)
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH
CORS(app)

session_manager = SessionManager()


def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return send_from_directory('web/templates', 'index.html')


@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('web/static', path)


@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: ' + ', '.join(Config.ALLOWED_EXTENSIONS)}), 400
        
        filename = secure_filename(file.filename)
        session_id = str(uuid.uuid4())
        filepath = Config.UPLOAD_FOLDER / f"{session_id}_{filename}"
        file.save(str(filepath))
        
        green_screen = request.form.get('green_screen', 'false').lower() == 'true'
        
        session = session_manager.create_session(filepath, green_screen)
        
        thread = threading.Thread(
            target=PuzzleSolver.solve_async,
            args=(session,),
            daemon=True
        )
        thread.start()
        
        return jsonify({
            'session_id': session.session_id,
            'message': 'Puzzle solving started'
        })
        
    except Exception as e:
        logger.error(f"Error in upload: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/status/<session_id>', methods=['GET'])
def get_status(session_id: str):
    session = session_manager.get_session(session_id)
    if not session:
        return jsonify({'error': 'Session not found'}), 404
    
    return jsonify(session.to_dict())


@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    sessions = session_manager.get_all_sessions()
    return jsonify({
        'sessions': [session.to_dict() for session in sessions]
    })


@app.route('/results/<session_id>/<filename>')
def get_result_file(session_id: str, filename: str):
    result_dir = Config.RESULTS_FOLDER / session_id
    if not result_dir.exists():
        return jsonify({'error': 'Results not found'}), 404
    
    return send_from_directory(result_dir, filename)


@app.route('/uploads/<filename>')
def get_upload_file(filename: str):
    return send_from_directory(Config.UPLOAD_FOLDER, filename)


@app.route('/api/sample/<filename>')
def get_sample_file(filename: str):
    if not Config.SAMPLES_FOLDER.exists():
        return jsonify({'error': 'Samples directory not found'}), 404
    
    sample_path = Config.SAMPLES_FOLDER / filename
    if not sample_path.exists():
        return jsonify({'error': 'Sample not found'}), 404
    
    return send_from_directory(Config.SAMPLES_FOLDER, filename)


@app.route('/api/robot-json/<session_id>', methods=['GET'])
def get_robot_json(session_id: str):
    session = session_manager.get_session(session_id)
    if not session:
        return jsonify({'error': 'Session not found'}), 404
    
    if session.status != SessionStatus.COMPLETED:
        return jsonify({'error': 'Puzzle solving not completed'}), 400
    
    if not session.puzzle_data:
        return jsonify({'error': 'Puzzle solution data not available'}), 500
    
    pieces = session.puzzle_data['pieces']
    dimensions = session.puzzle_data['dimensions']
    
    robot_instructions = []
    for idx, piece in enumerate(sorted(pieces, key=lambda p: (p['position']['y'], p['position']['x']))):
        instruction = {
            'step': idx + 1,
            'action': 'pick_and_place',
            'piece_id': piece['id'],
            'source_bbox': {
                'x': piece['bbox']['x_min'],
                'y': piece['bbox']['y_min'],
                'width': piece['bbox']['x_max'] - piece['bbox']['x_min'],
                'height': piece['bbox']['y_max'] - piece['bbox']['y_min']
            },
            'target_position': {
                'x': piece['position']['x'],
                'y': piece['position']['y']
            },
            'edges': piece['edges'],
            'is_border': piece['is_border'],
            'description': f"Pick piece {piece['id']} and place at position ({piece['position']['x']}, {piece['position']['y']})"
        }
        robot_instructions.append(instruction)
    
    robot_data = {
        'puzzle_id': session.session_id,
        'status': 'solved',
        'metadata': {
            'processing_time_seconds': (
                (session.end_time - session.start_time).total_seconds()
                if session.end_time else 0
            ),
            'green_screen_used': session.green_screen,
            'total_pieces': len(pieces),
            'puzzle_dimensions': dimensions,
            'timestamp': session.end_time.isoformat() if session.end_time else None
        },
        'solution': {
            'final_image_url': f'/results/{session_id}/result.png',
            'step_images': session.images,
            'pieces': pieces
        },
        'robot_instructions': {
            'version': '2.0',
            'type': 'puzzle_assembly',
            'coordinate_system': 'puzzle_relative',
            'description': 'Detailed robotic instructions for puzzle assembly with piece positions and rotations',
            'instructions': robot_instructions
        }
    }
    
    return jsonify(robot_data)


@app.route('/api/health', methods=['GET'])
def health():
    active_sessions = len(session_manager.get_all_sessions())
    processing_sessions = len([
        s for s in session_manager.get_all_sessions()
        if s.status == SessionStatus.PROCESSING
    ])
    
    return jsonify({
        'status': 'ok',
        'active_sessions': active_sessions,
        'processing_sessions': processing_sessions,
        'version': '2.0.0'
    })


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Resource not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500


def main():
    atexit.register(session_manager.cleanup_all)
    
    logger.info("=" * 60)
    logger.info("🧩 Starting PuzzleSolver Web Server")
    logger.info("=" * 60)
    logger.info(f"📍 Server address: http://{Config.HOST}:{Config.PORT}")
    logger.info(f"📁 Upload folder: {Config.UPLOAD_FOLDER.absolute()}")
    logger.info(f"📁 Results folder: {Config.RESULTS_FOLDER.absolute()}")
    logger.info(f"🎨 Sample puzzles: {Config.SAMPLES_FOLDER.absolute()}")
    logger.info("=" * 60)
    
    try:
        app.run(
            debug=Config.DEBUG,
            host=Config.HOST,
            port=Config.PORT,
            threaded=True
        )
    except KeyboardInterrupt:
        logger.info("\n🛑 Server stopped by user")
    except Exception as e:
        logger.error(f"❌ Server error: {e}")
        raise


if __name__ == '__main__':
    main()
