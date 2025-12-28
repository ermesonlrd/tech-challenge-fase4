from deepface import DeepFace
from typing import Dict, Optional
import numpy as np
from collections import defaultdict
import json

class FaceEmotionTracker:
    """Rastreia a identificação de rostos únicos e suas emoções no vídeo"""
    
    def __init__(self, threshold_similarity: float = 0.4, model_name: str = 'Facenet512'):
        """
        Args:
            threshold_similarity: Limiar de similaridade para considerar rostos como a mesma pessoa (0-1)
                                 Valores recomendados:
                                 - 0.3-0.4: Mais rigoroso (menos falsos positivos, pode perder alguns matches)
                                 - 0.5-0.6: Balanceado (padrão)
                                 - 0.7-0.8: Mais permissivo (mais matches, pode ter falsos positivos)
            model_name: Modelo de embedding (VGG-Face, Facenet, Facenet512, ArcFace, SFace)
                       - Facenet512: Mais preciso (recomendado)
                       - ArcFace: Alta precisão
                       - VGG-Face: Mais rápido, menos preciso
        """
        self.rostos_conhecidos = []  # Lista de embeddings dos rostos conhecidos
        self.contadores_emocoes = defaultdict(lambda: defaultdict(int))  # {face_id: {emocao: count}}
        self.contadores_poses = defaultdict(int)  # {pose: count}
        self.threshold = threshold_similarity
        self.model_name = model_name
        self.proximo_id = 0
        self.rostos_no_frame_atual = set()  # IDs já detectados no frame atual
        
        print(f"FaceEmotionTracker inicializado:")
        print(f"  - Modelo: {model_name}")
        print(f"  - Threshold: {threshold_similarity}")
    
    def iniciar_novo_frame(self):
        """Limpa o registro de rostos detectados no frame anterior"""
        self.rostos_no_frame_atual.clear()
    
    def rosto_ja_detectado_no_frame(self, face_id: int) -> bool:
        """
        Verifica se o rosto já foi detectado no frame atual
        
        Args:
            face_id: ID do rosto
            
        Returns:
            True se já foi detectado, False caso contrário
        """
        return face_id in self.rostos_no_frame_atual
    
    def marcar_rosto_detectado(self, face_id: int):
        """
        Marca um rosto como detectado no frame atual
        
        Args:
            face_id: ID do rosto
        """
        self.rostos_no_frame_atual.add(face_id)
    
    def calcular_embedding(self, face_roi: np.ndarray) -> Optional[np.ndarray]:
        """
        Calcula o embedding (representação vetorial) de um rosto
        
        Args:
            face_roi: Região do rosto
            
        Returns:
            Embedding do rosto ou None se falhar
        """
        try:
            # Verifica tamanho mínimo do rosto
            if face_roi.shape[0] < 80 or face_roi.shape[1] < 80:
                return None
            
            embedding = DeepFace.represent(
                face_roi,
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend='skip'  # Pula detecção pois já temos o rosto
            )
            
            if isinstance(embedding, list) and len(embedding) > 0:
                return np.array(embedding[0]['embedding'])
            return None
        except Exception as e:
            return None
    
    def calcular_similaridade(self, embedding1: np.ndarray, embedding2: np.ndarray, metrica: str = 'cosine') -> float:
        """
        Calcula a similaridade entre dois embeddings
        
        Args:
            embedding1: Primeiro embedding
            embedding2: Segundo embedding
            metrica: Métrica de distância ('cosine', 'euclidean', 'euclidean_l2')
            
        Returns:
            Similaridade (0-1, quanto maior mais similar)
        """
        if metrica == 'cosine':
            # Distância cosseno (melhor para reconhecimento facial)
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0
            
            cosine_similarity = dot_product / (norm1 * norm2)
            # Converte de [-1, 1] para [0, 1]
            return (cosine_similarity + 1) / 2
        
        elif metrica == 'euclidean':
            # Distância euclidiana
            distance = np.linalg.norm(embedding1 - embedding2)
            # Converte distância para similaridade (quanto menor a distância, maior a similaridade)
            # Normalização: assume distância máxima de 150 (típico para Facenet)
            return max(0, 1 - (distance / 150))
        
        elif metrica == 'euclidean_l2':
            # Distância euclidiana L2 normalizada
            embedding1_norm = embedding1 / np.linalg.norm(embedding1)
            embedding2_norm = embedding2 / np.linalg.norm(embedding2)
            distance = np.linalg.norm(embedding1_norm - embedding2_norm)
            return max(0, 1 - (distance / 2))
        
        return 0
    
    def identificar_ou_registrar_rosto(self, face_roi: np.ndarray) -> Optional[int]:
        """
        Identifica se o rosto já foi visto antes ou registra como novo
        
        Args:
            face_roi: Região do rosto
            
        Returns:
            ID do rosto (índice) ou None se falhar ou já foi detectado no frame
        """
        embedding = self.calcular_embedding(face_roi)
        
        if embedding is None:
            return None
        
        # Verifica se o rosto já foi visto antes
        melhor_match_id = None
        melhor_similaridade = 0
        
        for idx, rosto_conhecido in enumerate(self.rostos_conhecidos):
            similaridade = self.calcular_similaridade(embedding, rosto_conhecido)
            
            if similaridade >= self.threshold and similaridade > melhor_similaridade:
                melhor_similaridade = similaridade
                melhor_match_id = idx
        
        # Se encontrou um match, verifica se já foi detectado no frame atual
        if melhor_match_id is not None:
            if self.rosto_ja_detectado_no_frame(melhor_match_id):
                return None  # Já foi detectado neste frame
            return melhor_match_id
        
        # Rosto novo - adiciona à lista
        self.rostos_conhecidos.append(embedding)
        face_id = self.proximo_id
        self.proximo_id += 1
        return face_id
    
    def registrar_emocao(self, face_id: int, emocao: str) -> None:
        """
        Registra uma emoção para um rosto específico
        
        Args:
            face_id: ID do rosto
            emocao: Emoção detectada
        """
        self.contadores_emocoes[face_id][emocao] += 1
    
    def registrar_pose(self, pose: str) -> None:
        """
        Registra uma pose/ação detectada
        
        Args:
            pose: Ação/pose detectada (Deitado, Sentado, Em Pé, etc.)
        """
        self.contadores_poses[pose] += 1
    
    def obter_estatisticas(self) -> Dict:
        """
        Obtém estatísticas completas dos rostos, emoções e poses
        
        Returns:
            Dicionário com estatísticas
        """
        stats = {
            'total_rostos_unicos': len(self.rostos_conhecidos),
            'rostos': {},
            'poses': {}
        }
        
        # Estatísticas de rostos e emoções
        for face_id, emocoes in self.contadores_emocoes.items():
            total_frames = sum(emocoes.values())
            emocao_dominante = max(emocoes.items(), key=lambda x: x[1])[0] if emocoes else 'N/A'
            
            # Calcula porcentagens
            emocoes_percentuais = {
                emocao: {
                    'frames': count,
                    'porcentagem': round((count / total_frames) * 100, 2)
                }
                for emocao, count in emocoes.items()
            }
            
            # Detecta anomalia: neutral dominante com outras emoções similares
            anomalia_detectada = False
            if emocao_dominante == 'neutral':
                # Pega outras emoções (não neutral)
                outras_emocoes = [(e, d['porcentagem']) for e, d in emocoes_percentuais.items() if e != 'neutral']
                
                # Se tiver pelo menos 2 outras emoções
                if len(outras_emocoes) >= 2:
                    # Ordena por porcentagem
                    outras_emocoes.sort(key=lambda x: x[1], reverse=True)
                    
                    # Verifica se as duas maiores têm diferença < 5%
                    if len(outras_emocoes) >= 2:
                        diferenca = abs(outras_emocoes[0][1] - outras_emocoes[1][1])
                        if diferenca < 5.0:
                            anomalia_detectada = True
            
            stats['rostos'][f'Pessoa_{face_id + 1}'] = {
                'total_frames': total_frames,
                'emocao_dominante': emocao_dominante,
                'emocoes': emocoes_percentuais,
                'anomalia_detectada': anomalia_detectada
            }
        
        # Estatísticas de poses
        total_poses = sum(self.contadores_poses.values())
        if total_poses > 0:
            pose_dominante = max(self.contadores_poses.items(), key=lambda x: x[1])[0] if self.contadores_poses else 'N/A'
            
            poses_percentuais = {
                pose: {
                    'frames': count,
                    'porcentagem': round((count / total_poses) * 100, 2)
                }
                for pose, count in self.contadores_poses.items()
            }
            
            stats['poses'] = {
                'total_frames': total_poses,
                'pose_dominante': pose_dominante,
                'distribuicao': poses_percentuais
            }
        
        return stats


def gerar_relatorio_estatisticas(stats: Dict, arquivo_saida: str = 'estatisticas_video.json') -> None:
    """
    Gera relatório detalhado das estatísticas em arquivo JSON e imprime no console
    
    Args:
        stats: Dicionário com estatísticas
        arquivo_saida: Caminho do arquivo de saída
    """
    # Salva em arquivo JSON
    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    # Imprime relatório no console
    print("\n" + "="*70)
    print("RELATÓRIO DE ANÁLISE DE VÍDEO")
    print("="*70)
    
    print(f"\n📊 RESUMO GERAL:")
    print(f"   Total de pessoas únicas identificadas: {stats['total_rostos_unicos']}")
    
    # Relatório de Poses
    if stats.get('poses') and stats['poses'].get('total_frames', 0) > 0:
        print(f"\n🏃 ANÁLISE DE POSES/AÇÕES:")
        print("-"*70)
        print(f"   Total de frames com poses detectadas: {stats['poses']['total_frames']}")
        print(f"   Pose dominante: {stats['poses']['pose_dominante']}")
        print(f"   Distribuição de poses:")
        
        # Ordena poses por quantidade de frames
        poses_ordenadas = sorted(
            stats['poses']['distribuicao'].items(),
            key=lambda x: x[1]['frames'],
            reverse=True
        )
        
        for pose, info in poses_ordenadas:
            barra = "█" * int(info['porcentagem'] / 2)
            print(f"      - {pose:18s}: {info['frames']:4d} frames ({info['porcentagem']:5.1f}%) {barra}")
    
    # Relatório de Rostos
    print(f"\n👥 DETALHES POR PESSOA:")
    print("-"*70)
    
    for pessoa, dados in stats['rostos'].items():
        print(f"\n🔹 {pessoa}:")
        print(f"   • Total de frames detectados: {dados['total_frames']}")
        print(f"   • Emoção dominante: {dados['emocao_dominante']}")
        
        # Alerta de anomalia
        if dados.get('anomalia_detectada', False):
            print(f"   ⚠️  ANOMALIA DETECTADA: Emoção neutra dominante com múltiplas")
            print(f"       emoções conflitantes em proporções similares (< 5% diferença)")
        
        print(f"   • Distribuição de emoções:")
        
        # Ordena emoções por quantidade de frames
        emocoes_ordenadas = sorted(
            dados['emocoes'].items(), 
            key=lambda x: x[1]['frames'], 
            reverse=True
        )
        
        for emocao, info in emocoes_ordenadas:
            barra = "█" * int(info['porcentagem'] / 2)  # Barra visual
            print(f"      - {emocao:15s}: {info['frames']:4d} frames ({info['porcentagem']:5.1f}%) {barra}")
    
    print("\n" + "="*70)
    print(f"📄 Relatório completo salvo em: {arquivo_saida}")
    print("="*70 + "\n")