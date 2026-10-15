import psycopg2
from psycopg2.extras import RealDictCursor

class PostgresDB:
    def __init__(self, dbname, user, password, host="localhost", port=5432):
        """Initializes and keeps an open connection to PostgreSQL."""
        self.connection = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host,
            port=port
        )
        # Enable autocommit or commit manually per transaction
        self.connection.autocommit = False

    def close(self):
        """Closes the persistent database connection."""
        if self.connection and not self.connection.closed:
            self.connection.close()


    def get_document_action(self, document_id, file_hash):
        """
        Determines what action should be taken for a document, based on
        its currently active history row (actv_flg = 'Y').

        Returns:
            INSERT  -> document has never been recorded
            UPDATE  -> content hash differs from the active row
            RETRY   -> same content, but the last attempt did not succeed
            SKIP    -> same content, already processed successfully
        """

        query = """
            SELECT hashcontent, status
            FROM rag_document_history
            WHERE document_id = %s
              AND actv_flg = 'Y';
        """

        try:
            with self.connection.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:
                cursor.execute(query, (document_id,))
                record = cursor.fetchone()

            # End the read-only transaction so the connection is not
            # left "idle in transaction".
            self.connection.commit()

        except Exception:
            self.connection.rollback()
            raise

        if record is None:
            return "INSERT"

        if record["hashcontent"] != file_hash:
            return "UPDATE"

        if record["status"] == "SUCCESS":
            return "SKIP"

        return "RETRY"

    # ------------------------------------------------------------------
    # Recording results (SCD Type 2)
    # ------------------------------------------------------------------

    def record_success(self, document_id, source_path, filename, file_hash, extension):
        self._record_result(
            document_id, source_path, filename, file_hash, extension, "SUCCESS"
        )

    def record_failure(self, document_id, source_path, filename, file_hash, extension):
        self._record_result(
            document_id, source_path, filename, file_hash, extension, "RETRY_REQUIRED"
        )

    def _record_result(
        self, document_id, source_path, filename, file_hash, extension, status
    ):
        """
        Write the outcome of one processing attempt, in a single transaction.

        - No active row            -> insert version 1 (or max+1).
        - Active row, same hash    -> update status in place (a retry is
                                      not a new version of the content).
        - Active row, different hash -> expire it and insert version + 1,
                                      so the active row always describes
                                      what is currently in the vector store.
        """

        try:
            with self.connection.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                cursor.execute(
                    """
                    SELECT record_id, hashcontent
                    FROM rag_document_history
                    WHERE document_id = %s AND actv_flg = 'Y'
                    FOR UPDATE;
                    """,
                    (document_id,),
                )
                active = cursor.fetchone()

                if active and active["hashcontent"] == file_hash:
                    cursor.execute(
                        """
                        UPDATE rag_document_history
                        SET status = %s,
                            source_path = %s,
                            filename = %s,
                            update_timestamp = CURRENT_TIMESTAMP
                        WHERE record_id = %s;
                        """,
                        (status, str(source_path), filename, active["record_id"]),
                    )

                else:
                    if active:
                        cursor.execute(
                            """
                            UPDATE rag_document_history
                            SET actv_flg = 'N',
                                expiry_date = CURRENT_TIMESTAMP,
                                update_timestamp = CURRENT_TIMESTAMP
                            WHERE record_id = %s;
                            """,
                            (active["record_id"],),
                        )

                    cursor.execute(
                        """
                        INSERT INTO rag_document_history (
                            document_id, source_path, filename, hashcontent,
                            extension, version_number, status, actv_flg,
                            effective_from
                        )
                        VALUES (
                            %s, %s, %s, %s, %s,
                            (SELECT COALESCE(MAX(version_number), 0) + 1
                             FROM rag_document_history WHERE document_id = %s),
                            %s, 'Y', CURRENT_TIMESTAMP
                        );
                        """,
                        (
                            document_id, str(source_path), filename, file_hash,
                            extension, document_id, status,
                        ),
                    )

            self.connection.commit()

        except Exception:
            self.connection.rollback()
            raise
