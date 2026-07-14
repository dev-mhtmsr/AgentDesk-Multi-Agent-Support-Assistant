"""
Ticket persistence backed by the `tickets` table created in init_db.sql.
Kept intentionally simple (raw psycopg2, no ORM) to match the rest of the
retrieval layer and keep the MCP server easy to read end-to-end.
"""
from typing import Literal, TypedDict

import psycopg2

from app.config import get_settings

Priority = Literal["normal", "high", "urgent"]


class Ticket(TypedDict):
    id: int
    customer: str
    issue: str
    priority: str
    status: str


def create_ticket(customer: str, issue: str, priority: Priority = "normal") -> Ticket:
    with psycopg2.connect(get_settings().database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO tickets (customer, issue, priority, status)
            VALUES (%s, %s, %s, 'open')
            RETURNING id, customer, issue, priority, status
            """,
            (customer, issue, priority),
        )
        row = cur.fetchone()
        conn.commit()
        return {
            "id": row[0], "customer": row[1], "issue": row[2],
            "priority": row[3], "status": row[4],
        }


def escalate_ticket(ticket_id: int, reason: str) -> Ticket:
    with psycopg2.connect(get_settings().database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE tickets
            SET status = 'escalated', priority = 'urgent',
                issue = issue || E'\n\n[Escalation reason] ' || %s
            WHERE id = %s
            RETURNING id, customer, issue, priority, status
            """,
            (reason, ticket_id),
        )
        row = cur.fetchone()
        conn.commit()
        if row is None:
            raise ValueError(f"No ticket found with id={ticket_id}")
        return {
            "id": row[0], "customer": row[1], "issue": row[2],
            "priority": row[3], "status": row[4],
        }
