#!/usr/bin/env python3
"""Search `Meaning` rows containing all lemmatized tokens of an MWE.

Usage:
  python scripts/search_meaning_lemmatized.py --mwe "dat ortul popii" [--db-uri mysql://user:pass@host/db] [--limit 200]

Requirements:
  pip install PyMySQL spacy
  python -m spacy download ro_core_news_sm
"""
import re
import os
import sys
import argparse
from typing import List, Tuple, Optional

try:
    import pymysql
except Exception:
    print('Please install PyMySQL: pip install PyMySQL', file=sys.stderr)
    raise

try:
    import spacy
except Exception:
    print('Please install spaCy and the Romanian model:', file=sys.stderr)
    print('  pip install spacy')
    print('  python -m spacy download ro_core_news_sm')
    raise


def parse_db_uri(uri: str) -> Tuple[str, str, str, str]:
    m = re.match(r"mysql://(?P<user>[^:@]+)(:(?P<pw>[^@]+))?@(?P<host>[^/]+)(/(?P<db>.+))?", uri)
    if not m:
        raise ValueError(f"Invalid DB URI: {uri}")
    user = m.group('user')
    pw = m.group('pw') or ''
    host = m.group('host')
    db = m.group('db') or ''
    return host, user, pw, db


def find_db_uri_from_config(paths: List[str]) -> Optional[str]:
    pattern = re.compile(r"const\s+DATABASE\s*=\s*'([^']+)';")
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            with open(p, 'r', encoding='utf-8') as f:
                for line in f:
                    m = pattern.search(line)
                    if m:
                        return m.group(1)
        except Exception:
            continue
    return None


def lemmatize_mwe(mwe: str, nlp) -> List[str]:
    doc = nlp(mwe)
    lemmas = []
    for tok in doc:
        if tok.is_space:
            continue
        # keep word-like tokens
        if re.match(r"[\wăîâșțĂÎÂȘȚ]+", tok.text, flags=re.UNICODE):
            lem = tok.lemma_.lower()
            lemmas.append(lem)
    return lemmas


def build_query_for_lemmas(lemmas: List[str], limit: int = 200) -> Tuple[str, List[str]]:
    where = ["m.parentId = 0"]
    params: List[str] = []
    for L in lemmas:
        where.append("LOWER(m.internalRep) LIKE %s")
        params.append(f"%{L}%")
    sql = "SELECT m.id, m.internalRep FROM `Meaning` m WHERE " + " AND ".join(where) + f" LIMIT {int(limit)};"
    return sql, params


def connect_mysql(host, user, password, db):
    return pymysql.connect(host=host, user=user, password=password, database=db, charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mwe', required=True)
    p.add_argument('--db-uri', required=False, help='mysql://user[:pass]@host/db')
    p.add_argument('--limit', type=int, default=200)
    args = p.parse_args()

    db_uri = args.db_uri
    if db_uri is None:
        cfg_paths = [
            os.path.join('dexonline-docker', 'dexonline', 'Config.php'),
            os.path.join('dexonline-docker', 'dexonline', 'Config.php.sample'),
        ]
        found = find_db_uri_from_config(cfg_paths)
        if found:
            db_uri = found
            print(f'Found DB URI in config: {db_uri}')

    if db_uri is None:
        print('Provide --db-uri or ensure dexonline Config.php is available.', file=sys.stderr)
        sys.exit(1)

    host, user, pw, db = parse_db_uri(db_uri)
    if not db:
        print('Database name missing in URI', file=sys.stderr)
        sys.exit(1)

    try:
        nlp = spacy.load('ro_core_news_sm')
    except Exception as e:
        print('Failed loading Romanian spaCy model: run `python -m spacy download ro_core_news_sm`', file=sys.stderr)
        raise

    lemmas = lemmatize_mwe(args.mwe, nlp)
    if not lemmas:
        print('No lemmas extracted from MWE', file=sys.stderr)
        sys.exit(1)

    sql, params = build_query_for_lemmas(lemmas, limit=args.limit)

    conn = connect_mysql(host, user, pw, db)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            print(f'Found {len(rows)} rows matching all lemmas: {lemmas}')
            for r in rows:
                print('---')
                print('id=', r['id'])
                snippet = r['internalRep'].replace('\n', ' ')[:400]
                print(snippet)
    finally:
        conn.close()


if __name__ == '__main__':
    main()
