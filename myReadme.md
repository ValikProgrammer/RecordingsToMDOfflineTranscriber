## Implementation Notes
There are limitations in computing power and RAM usage. The stages that can run simultaniously (detecting language via cpu, transcribing via gpu) do so. Other things that share same resources and conflict with each other run in seperately. Stages are also implemented to involve human-being into judging and approving future changes.

## Code parts

#### Preprocessing
Trimmer (identify, apply)
 - (run before transciber to remove silent parts)

#### Transcribing
Language identifyer (cpu, whisper-fast)
    - works alongside transcriber
Transciber --text (gpu,whisper)
    - Transcribes the text - main Unit
Diarizer --dirize
    - by default runs seperately from transcriber, but the are inteded to run together 
    - VoicePrints - are not used 

#### Summarizing

Summarizer --summory
    - adds summory, topics and decisions made (if >45 min)
Prettyer --pretty 
    - makes the whole text looks good and readable. Removes junk words and improves the work of transciber.

#### Post Editing
Renamer (classify rename, apply rename) 
    - can be run afther summory is created

FULL: Lang+Transcribe+Diarize+Summarize+Pretty.

## Ideas
Mark sensitive files - sensetive once will be summorised here with Qwen
Not sensetive once will be summorized with Gpt4o-mini. Price: ... 

## Pre-typed text
The idea is to get usefull infromation from all your recordings so that you can understand what was sicussed in the recording, using timestamp go to this part and relisten if necessary, but also you are not obliged to use recording at all - the qulity should be on that level to be able to catch all the detailes and write them in a neat text that is enjoyble to read. 
Techical decisions/idea behind local run.
Philisophy: Sensetive information does not leave device, minimum money spend with the highest quluity possible
We do not use whisper API, because whisper takes money per 1m audio and for 100h of audio if will be 36$.
The quality of transcription is rougly the same on mac and it's quite fast - around 6hours of computing for 100h of audio. That's achivable with just one night of computing.
For files you are okay with sending them to external API it's better to do so - pretty text is cheat to get (2-3$ on gpt4o-mini 100h of audio) and the quality is roughly 20% better then qwen can do. 

If you belive your pc is powerfull enoght you may run all in parallel.
флаг -- parallel чтобы все параллельно делать.

Explanation of the behaviour. 
Some usefull flags and usecases :
All other flags can be found later in this readme or acessed with —help command.

## RUN

Don't forget to activate venv
```bash
source .venv/bin/activate
```

Делаю Diarize сейчас чтобы он отедльно мог работать после транскрипта. Так же 
Добавляют multy-staginf flags в манифесте.  



Стадия Text+Diarize

### Transcibe



Просто в терминале:
```bash
python -m transcriber --transcribe --language auto --jobs 2 \
  --input-folder "Recordings_copy/trim_not_required" \
  --out ./night_run/out --systems-folder ./night_run/systems --logs-folder ./night_run/logs
```
Durable (переживёт сон/закрытие терминала — рекомендую для долгого прогона):
```bash
nohup caffeinate -is python -m transcriber --transcribe --language auto --jobs 2 \
  --input-folder "Recordings_copy/trim_not_required" \
  --out ./night_run/out --systems-folder ./night_run/systems --logs-folder ./night_run/logs \
  --no-progress > night_run/run.log 2>&1 &
```

### Summory
Summory reads raw JSON from --systems-folder/raw, not from --input-folder. 
So to run it, provide systems folder path.
```bash
python -m transcriber --summary --pretty \
  --systems-folder ./night_run/systems --out ./night_run/out \
  --logs-folder ./night_run/logs --llm-model qwen2.5:14b
```



python -m transcriber --summory --pretty --only ML_seminar. --language auto --jobs 2 \
  --input-folder "Recordings_copy/trim_not_required" \
  --out ./night_run/out --systems-folder ./night_run/systems --logs-folder ./night_run/logs