"""Produce O9 evidence from already verified, completed experiments."""
from pathlib import Path
import argparse,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def finalize(directory:Path):
 phase='O12' if 'o12_' in str(directory).lower() else 'O11' if 'o11_' in str(directory).lower() else 'O10' if 'o10_' in str(directory).lower() else 'O9'
 results=json.loads((directory/'results.json').read_text(encoding='utf-8'))
 checked=json.loads((directory/'verificacion_accuracy.json').read_text(encoding='utf-8'))
 if len(results)!=len(checked):raise ValueError('unverified_results')
 frame=pd.read_parquet(ROOT/'data/experimental/o9_lr_advanced/features_o9.parquet')
 baselines=[]
 for mode,target in [('1x2','resultado_1x2'),('over_under','target_over_under'),('btts','target_btts')]:
  for year in (2021,2022,2023):
   train=frame.loc[frame.season<year,target];held=frame.loc[frame.season==year,target]
   majority=train.value_counts().idxmax()
   baselines.append({'mode':mode,'year':year,'training_majority':majority,'accuracy':float((held==majority).mean())})
 pd.DataFrame(baselines).to_csv(directory/'baselines.csv',index=False)
 ranking=sorted(checked,key=lambda row:(-row['accuracy'],-row['f1_macro']))
 lines=[f'# {phase}: resultados experimentales','',f'Comparaciones completas y verificadas: {len(checked)}.','', '2019–2023 únicamente. Cortes externos 2021–2023 previamente observados; no son prueba independiente intacta.','', '## Resultados por modalidad','']
 for mode in ('1x2','over_under','btts'):
  lines.append(f'### {mode}')
  for row in ranking:
   if row['mode']==mode:lines.append(f"- {row['id']}: {row['correct']}/{row['matches']} ({row['accuracy']:.2%}), F1 macro {row['f1_macro']:.2%}, log loss {row['log_loss']:.3f}.")
  lines.append('')
 lines += ['## Referencias históricas','', 'O5-FAST y O6 incluyeron algoritmos descartados posteriormente. O7 balanceada 1X2: 51.49%; O8 balanceada 1X2: mejor 51.23%. Comparar sólo la misma modalidad y los mismos cortes.','', '## Próxima evaluación','', 'Congelar el procedimiento de selección, variables, regularización y reglas; registrar hashes y solicitar autorización explícita antes de abrir las etiquetas 2025. No ajustar nuevamente con ese conjunto.']
 (directory/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 omitted='O12 comparó agregados por posición y ponderación temporal; entradas y despejes no tenían cobertura utilizable y se excluyeron. La selección L1 secuencial no se implementó.' if phase=='O12' else 'O11 se centró en contexto competitivo y convergencia estricta; no incorporó ponderación temporal, xG ni estadísticas por posición.' if phase=='O11' else 'No se incorporó ponderación temporal de muestras en O10. Las correcciones de probabilidad y temperatura se eligieron exclusivamente con OOF interno.' if phase=='O10' else 'No se incorporó ponderación temporal de muestras, corrección de probabilidad, calibración OOF ni PCA en O9.'
 (directory/'limitaciones.md').write_text(f'# Limitaciones\n\nResultados exploratorios en temporadas ya consultadas. {omitted} El objetivo 60% sólo se declarará si el verificador confirma un candidato completo.\n',encoding='utf-8')
 return {'verified':len(checked),'best_1x2':next((row for row in ranking if row['mode']=='1x2'),None)}

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);print(json.dumps(finalize(parser.parse_args().directory),ensure_ascii=False,indent=2))
