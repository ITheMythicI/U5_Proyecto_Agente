import json
import pandas as pd
import pytest
from scripts.verify_o7 import verify

def test_known_binary_accuracy_and_duplicate_rejection(tmp_path):
    rows=[]
    for year in (2021,2022,2023):
        for i in range(380):
            rows.append({"match_id":year*1000+i,"season":year,"actual":"Over","predicted":"Over" if i%2==0 else "Under","p_over":.7 if i%2==0 else .3,"p_under":.3 if i%2==0 else .7})
    frame=pd.DataFrame(rows)
    frame.to_csv(tmp_path/'predictions_over_under_original.csv',index=False)
    report=[{"id":"over_under_original","mode":"over_under","accuracy":.5,"folds":[{"year":y,"accuracy":.5} for y in (2021,2022,2023)]}]
    (tmp_path/'results.json').write_text(json.dumps(report),encoding='utf-8')
    value=verify(tmp_path)[0]
    assert value['matches']==1140 and value['correct']==570 and value['accuracy']==.5
    frame.loc[1,'match_id']=frame.loc[0,'match_id']
    frame.to_csv(tmp_path/'predictions_over_under_original.csv',index=False)
    with pytest.raises(ValueError,match='duplicate'): verify(tmp_path)
